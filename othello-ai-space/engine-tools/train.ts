// Train pattern-evaluation weights by SGD on self-play outcomes.
// Model (discs, Black perspective): sum over pattern instances of
// W[stage][class][canonIndex] + mobilityCoef[stage]*(blackMob-whiteMob)
// + potentialCoef[stage]*(blackPot-whitePot). Colour antisymmetry is
// enforced by augmenting every position with its colour swap (target negated)
// and by antisymmetrising the exported weights.
// Usage: bun engine-tools/train.ts <outWeightsJson> <trainFile...> [--epochs N]
import {
  PATTERN_CLASSES, PATTERN_INSTANCES, NUM_INSTANCES, NUM_STAGES,
  patternIndicesFromBoard, stageOf,
} from "../client/src/patterns";
import { BLACK, WHITE, evaluate as oldEvaluate, legalMoves, opponent, type Color } from "./old/othello";
import { mulberry32 } from "./common";

const args = process.argv.slice(2);
const outPath = args[0]!;
const epochIdx = args.indexOf("--epochs");
const epochs = epochIdx >= 0 ? Number(args[epochIdx + 1]) : 24;
const tanhIdx = args.indexOf("--tanh");
const tanhScale = tanhIdx >= 0 ? Number(args[tanhIdx + 1]) : 0;
const flagIdx = [epochIdx, tanhIdx].filter((i) => i >= 0);
const files = args.slice(1, flagIdx.length ? Math.min(...flagIdx) : undefined);
// Optional target compression: blowout margins under noisy self-play inflate
// the evaluation scale; tanh keeps small margins linear and caps blowouts.
const transformTarget = (d: number) =>
  tanhScale > 0 ? tanhScale * Math.tanh(d / tanhScale) : d;

interface Sample {
  stage: number;
  /** Canonical slot per instance. */
  slots: Int32Array;
  mobDiff: number; // black - white mobility
  potDiff: number;
  target: number; // final disc diff, black perspective
  oldEval: number; // hand-tuned heuristic eval, discs, black perspective
}

function mobilityFeatures(board: Int8Array): { mob: number; pot: number } {
  const bMob = legalMoves(board, BLACK).length;
  const wMob = legalMoves(board, WHITE).length;
  // Potential mobility: empty squares adjacent to opponent discs.
  let bPot = 0, wPot = 0;
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] !== 0) continue;
    const r = (sq / 8) | 0, c = sq % 8;
    let adjB = false, adjW = false;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      const nr = r + dr, nc = c + dc;
      if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
      const v = board[nr * 8 + nc]!;
      if (v === BLACK) adjB = true;
      else if (v === WHITE) adjW = true;
    }
    if (adjW) bPot++;
    if (adjB) wPot++;
  }
  return { mob: bMob - wMob, pot: bPot - wPot };
}

const rawIdx = new Int32Array(NUM_INSTANCES);
function makeSample(board: Int8Array, target: number, color: Color): Sample {
  patternIndicesFromBoard(board, rawIdx);
  const slots = new Int32Array(NUM_INSTANCES);
  let discs = 0;
  for (let i = 0; i < 64; i++) if (board[i] !== 0) discs++;
  for (let ii = 0; ii < NUM_INSTANCES; ii++) {
    const cls = PATTERN_INSTANCES[ii]!.cls;
    slots[ii] = PATTERN_CLASSES[cls]!.canon[rawIdx[ii]!]!;
  }
  const { mob, pot } = mobilityFeatures(board);
  const oldEval = ((color === BLACK ? 1 : -1) * oldEvaluate(board, color)) / 100;
  return { stage: stageOf(discs), slots, mobDiff: mob, potDiff: pot, target, oldEval };
}

const samples: Sample[] = [];
let gamesApprox = 0;
for (const file of files) {
  const text = await Bun.file(file).text();
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const { b, c, d } = JSON.parse(line) as { b: string; c: number; d: number };
    const board = new Int8Array(64);
    for (let i = 0; i < 64; i++) board[i] = b.charCodeAt(i) - 48;
    samples.push(makeSample(board, transformTarget(d), c as Color));
    // Colour swap augmentation.
    const swapped = new Int8Array(64);
    for (let i = 0; i < 64; i++) swapped[i] = board[i] === 0 ? 0 : 3 - board[i]!;
    samples.push(makeSample(swapped, -transformTarget(d), opponent(c as Color)));
    gamesApprox++;
  }
}
console.log(`samples=${samples.length} (positions=${gamesApprox}, x2 colour-swap)`);

// Hold out every 10th sample pair for validation (by position order blocks).
const train: Sample[] = [];
const valid: Sample[] = [];
samples.forEach((s, i) => {
  if (((i / 2) | 0) % 10 === 9) valid.push(s);
  else train.push(s);
});

// Weights: [stage][class] Float32Array(canonSize); plus mobility coefs.
const W: Float32Array[][] = [];
for (let s = 0; s < NUM_STAGES; s++) {
  W.push(PATTERN_CLASSES.map((pc) => new Float32Array(pc.canonSize)));
}
const mobCoef = new Float64Array(NUM_STAGES).fill(0.1);
const potCoef = new Float64Array(NUM_STAGES).fill(0.03);
const bias = new Float64Array(NUM_STAGES); // should stay ~0 by antisymmetry

function predict(s: Sample): number {
  let v = bias[s.stage]! + mobCoef[s.stage]! * s.mobDiff + potCoef[s.stage]! * s.potDiff;
  const Ws = W[s.stage]!;
  for (let ii = 0; ii < NUM_INSTANCES; ii++) {
    v += Ws[PATTERN_INSTANCES[ii]!.cls]![s.slots[ii]!]!;
  }
  return v;
}

function rmse(set: Sample[]): number {
  let se = 0;
  for (const s of set) {
    const e = predict(s) - s.target;
    se += e * e;
  }
  return Math.sqrt(se / set.length);
}

// Polyak averaging of weights over the second half of training.
const avgW: Float32Array[][] = W.map((Ws) => Ws.map((w) => new Float32Array(w.length)));
const avgMob = new Float64Array(NUM_STAGES);
const avgPot = new Float64Array(NUM_STAGES);
const avgBias = new Float64Array(NUM_STAGES);
let avgCount = 0;
function snapshotAvg(): void {
  for (let s = 0; s < NUM_STAGES; s++) {
    PATTERN_CLASSES.forEach((pc, cls) => {
      const a = avgW[s]![cls]!;
      const w = W[s]![cls]!;
      for (let i = 0; i < pc.canonSize; i++) a[i] = a[i]! + w[i]!;
    });
    avgMob[s]! += mobCoef[s]!;
    avgPot[s]! += potCoef[s]!;
    avgBias[s]! += bias[s]!;
  }
  avgCount++;
}

console.log(`initial valid RMSE=${rmse(valid).toFixed(3)} discs`);
{
  let se = 0;
  for (const s of valid) se += (s.oldEval - s.target) ** 2;
  console.log(`old heuristic valid RMSE=${Math.sqrt(se / valid.length).toFixed(3)} discs`);
  for (let stage = 0; stage < NUM_STAGES; stage++) {
    const set = valid.filter((x) => x.stage === stage);
    if (!set.length) continue;
    let s2 = 0;
    for (const s of set) s2 += (s.oldEval - s.target) ** 2;
    console.log(`  stage ${stage}: old RMSE=${Math.sqrt(s2 / set.length).toFixed(3)} (n=${set.length})`);
  }
}
const rng = mulberry32(42);
const order = new Int32Array(train.length);
for (let i = 0; i < order.length; i++) order[i] = i;
const L2 = 1e-5;
for (let epoch = 0; epoch < epochs; epoch++) {
  // Shuffle.
  for (let i = order.length - 1; i > 0; i--) {
    const j = (rng() * (i + 1)) | 0;
    const t = order[i]!; order[i] = order[j]!; order[j] = t;
  }
  const lr = 0.004 / (1 + epoch * 0.35);
  let se = 0;
  for (const oi of order) {
    const s = train[oi]!;
    const pred = predict(s);
    let err = pred - s.target;
    se += err * err;
    // Huber-ish clipping: outcome labels are noisy (single game result).
    if (err > 12) err = 12 + (err - 12) * 0.1;
    else if (err < -12) err = -12 + (err + 12) * 0.1;
    const g = lr * err;
    const Ws = W[s.stage]!;
    for (let ii = 0; ii < NUM_INSTANCES; ii++) {
      const w = Ws[PATTERN_INSTANCES[ii]!.cls]!;
      const slot = s.slots[ii]!;
      w[slot] = w[slot]! - g - lr * L2 * w[slot]!;
    }
    mobCoef[s.stage]! -= g * s.mobDiff;
    potCoef[s.stage]! -= g * s.potDiff;
    bias[s.stage]! -= g;
  }
  console.log(
    `epoch ${epoch + 1}/${epochs} lr=${lr.toFixed(5)} trainRMSE=${Math.sqrt(se / train.length).toFixed(3)} validRMSE=${rmse(valid).toFixed(3)}`,
  );
  if (epoch + 1 > epochs / 2) snapshotAvg();
}

// Choose between final and Polyak-averaged weights by validation RMSE.
if (avgCount > 0) {
  const finalRmse = rmse(valid);
  const savedW = W.map((Ws) => Ws.map((w) => Float32Array.from(w)));
  const savedMob = Float64Array.from(mobCoef);
  const savedPot = Float64Array.from(potCoef);
  const savedBias = Float64Array.from(bias);
  for (let s = 0; s < NUM_STAGES; s++) {
    PATTERN_CLASSES.forEach((pc, cls) => {
      const w = W[s]![cls]!;
      const a = avgW[s]![cls]!;
      for (let i = 0; i < pc.canonSize; i++) w[i] = a[i]! / avgCount;
    });
    mobCoef[s] = avgMob[s]! / avgCount;
    potCoef[s] = avgPot[s]! / avgCount;
    bias[s] = avgBias[s]! / avgCount;
  }
  const avgRmse = rmse(valid);
  console.log(`final valid RMSE=${finalRmse.toFixed(3)} polyak valid RMSE=${avgRmse.toFixed(3)}`);
  if (avgRmse >= finalRmse) {
    for (let s = 0; s < NUM_STAGES; s++) {
      PATTERN_CLASSES.forEach((_pc, cls) => W[s]![cls]!.set(savedW[s]![cls]!));
      mobCoef[s] = savedMob[s]!;
      potCoef[s] = savedPot[s]!;
      bias[s] = savedBias[s]!;
    }
    console.log("using final weights");
  } else {
    console.log("using polyak-averaged weights");
  }
}

// Per-stage validation RMSE.
for (let s = 0; s < NUM_STAGES; s++) {
  const set = valid.filter((x) => x.stage === s);
  if (set.length) console.log(`stage ${s} (discs ${4 + s * 8}-${11 + s * 8}): n=${set.length} RMSE=${rmse(set).toFixed(3)} mobCoef=${mobCoef[s]!.toFixed(3)} potCoef=${potCoef[s]!.toFixed(3)} bias=${bias[s]!.toFixed(3)}`);
}

// Antisymmetrise: W'[slot(i)] = (W[slot(i)] - W[slot(complement(i))]) / 2.
function complementIndex(idx: number, n: number): number {
  let out = 0, pow = 1, rest = idx;
  for (let i = 0; i < n; i++) {
    const d = rest % 3;
    rest = (rest / 3) | 0;
    out += (d === 0 ? 0 : 3 - d) * pow;
    pow *= 3;
  }
  return out;
}
for (let s = 0; s < NUM_STAGES; s++) {
  PATTERN_CLASSES.forEach((pc, cls) => {
    const w = W[s]![cls]!;
    const orig = Float32Array.from(w);
    const n = pc.instances[0]!.length;
    const done = new Uint8Array(pc.canonSize);
    for (let idx = 0; idx < pc.size; idx++) {
      const slot = pc.canon[idx]!;
      if (done[slot]) continue;
      done[slot] = 1;
      const compSlot = pc.canon[complementIndex(idx, n)]!;
      w[slot] = (orig[slot]! - orig[compSlot]!) / 2;
    }
  });
}
console.log(`after antisymmetrise valid RMSE=${rmse(valid).toFixed(3)}`);

await Bun.write(outPath, JSON.stringify({
  stages: NUM_STAGES,
  classes: PATTERN_CLASSES.map((pc) => ({ name: pc.name, canonSize: pc.canonSize })),
  mobCoef: [...mobCoef],
  potCoef: [...potCoef],
  weights: W.map((Ws) => Ws.map((w) => [...w].map((v) => Math.round(v * 10000) / 10000))),
}));
console.log(`wrote ${outPath}`);
void opponent;
