// Paired A/B match between two engine checkouts, with pair-level confidence
// intervals and an SPRT stopping rule.
//
// Usage: bun engine-tools/sprt.ts <engineA.ts> <engineB.ts> [options]
//   --pairs N     maximum opening pairs (default 200; 2 games per pair)
//   --ms N        time per move (default 150); --depth N uses fixed depth
//   --jobs N      worker processes (default 3)
//   --seed N      opening seed (default 1); --plies N random plies (default 8)
//   --openings F  take openings from a file (one JSON move list per line), so
//                 that lopsided random lines do not hide the difference
//   --exact N     exact-solve threshold in empties (default 16)
//   --elo0/--elo1 SPRT hypotheses (default 0 / 25), alpha = beta = 0.05
//   --tuneA/--tuneB JSON  ENGINE_TUNING overrides for one side
//   --max-sec N   stop after N seconds (default 50)
//
// Both games of a pair share an opening, so they are correlated: statistics
// use the pair score (0..2) as the unit, never the individual game. Stopping
// early on the SPRT biases the Elo point estimate; quote a fixed-length run
// (--no-stop) when reporting strength.
import { mulberry32, randomOpening, playGame, eloFromScore } from "./common";

const argv = process.argv.slice(2);
const opt = (name: string, def: string) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1]! : def;
};
const pathA = argv[0]!, pathB = argv[1]!;
const pairs = Number(opt("pairs", "200"));
const ms = Number(opt("ms", "150"));
const depth = Number(opt("depth", "0"));
const jobs = Number(opt("jobs", "3"));
const seed = Number(opt("seed", "1"));
const plies = Number(opt("plies", "8"));
const exact = Number(opt("exact", "16"));
const maxSec = Number(opt("max-sec", "50"));
const elo0 = Number(opt("elo0", "0")), elo1 = Number(opt("elo1", "25"));
const bookFile = opt("openings", "");
const book: number[][] | null = bookFile ? (await Bun.file(bookFile).text()).trim().split("\n").map((l) => JSON.parse(l)) : null;
const noStop = argv.includes("--no-stop");

if (process.env.SPRT_WORKER) {
  const load = async (p: string, tune: string, tag: string) => {
    // The query keeps two sides separate even when both paths are equal.
    const e = await import(`${require("node:path").resolve(p)}?${tag}`);
    if (e.ENGINE_TUNING) Object.assign(e.ENGINE_TUNING, JSON.parse(tune));
    return e;
  };
  const A = await load(pathA, opt("tuneA", "{}"), "a");
  const B = await load(pathB, opt("tuneB", "{}"), "b");
  const deadline = performance.now() + maxSec * 1000;
  const id = Number(process.env.SPRT_WORKER);
  for (let p = id; p < pairs && performance.now() < deadline; p += jobs) {
    const opening = book ? book[(seed * 7 + p) % book.length]! : randomOpening(plies, mulberry32(seed + p * 100003));
    let score = 0, discs = 0;
    const games: number[] = [];
    for (const aBlack of [true, false]) {
      A.clearTranspositionTable?.(); B.clearTranspositionTable?.();
      const r = playGame(opening, (board, color) => {
        const e = (color === 1) === aBlack ? A : B;
        return depth > 0
          ? e.chooseFixedDepth(board, color, depth, exact).move
          : e.chooseMove(board, color, 4, {
              depth: 30, timeMs: ms, exactEmpties: exact, exactTimeMs: ms * 20,
              exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
              blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
            }).move;
      });
      const d = (r.black - r.white) * (aBlack ? 1 : -1);
      const s = d > 0 ? 1 : d < 0 ? 0 : 0.5;
      games.push(s); score += s; discs += d;
    }
    console.log(JSON.stringify({ p, score, discs, games }));
  }
  process.exit(0);
}

const scores: number[] = [];
let w = 0, d = 0, l = 0, discs = 0, done = false;
const rate = (elo: number) => 1 / (1 + 10 ** (-elo / 400));
function llr(): number {
  const n = scores.length;
  if (n < 10) return 0;
  const m = scores.reduce((a, b) => a + b, 0) / n / 2;
  const v = scores.reduce((a, b) => a + (b / 2 - m) ** 2, 0) / (n - 1);
  const s0 = rate(elo0), s1 = rate(elo1);
  return v === 0 ? 0 : (n * (s1 - s0) * (2 * m - s0 - s1)) / (2 * v);
}
const bound = Math.log(0.95 / 0.05);
const t0 = performance.now();
const procs = Array.from({ length: jobs }, (_, i) =>
  Bun.spawn([process.execPath, import.meta.path, ...argv], {
    env: { ...process.env, SPRT_WORKER: String(i) }, stdout: "pipe", stderr: "inherit",
  }),
);
await Promise.all(procs.map(async (proc) => {
  let buf = "";
  const dec = new TextDecoder();
  for await (const chunk of proc.stdout) {
    buf += dec.decode(chunk, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop()!;
    for (const line of lines) {
      if (!line || done) continue;
      const r = JSON.parse(line) as { score: number; discs: number; games: number[] };
      scores.push(r.score); discs += r.discs;
      for (const g of r.games) { if (g === 1) w++; else if (g === 0) l++; else d++; }
      if (!noStop && Math.abs(llr()) >= bound) { done = true; procs.forEach((p) => p.kill()); }
    }
  }
}));
const codes = await Promise.all(procs.map((p) => p.exited));
if (!done && codes.some((c) => c !== 0)) { console.error("worker failed", codes); process.exit(1); }
const n = scores.length;
const mean = scores.reduce((a, b) => a + b, 0) / n / 2;
const sd = Math.sqrt(scores.reduce((a, b) => a + (b / 2 - mean) ** 2, 0) / Math.max(1, n - 1));
const half = 1.96 * sd / Math.sqrt(n);
const L = llr();
console.log(JSON.stringify({
  games: 2 * n, w, d, l, rate: +mean.toFixed(4), ci95: [+(mean - half).toFixed(4), +(mean + half).toFixed(4)],
  elo: Math.round(eloFromScore(mean)), eloCI: [Math.round(eloFromScore(mean - half)), Math.round(eloFromScore(mean + half))],
  avgDiscs: +(discs / (2 * n)).toFixed(2), llr: +L.toFixed(2),
  sprt: L >= bound ? "accept" : L <= -bound ? "reject" : "undecided", sec: Math.round((performance.now() - t0) / 1000),
}));
