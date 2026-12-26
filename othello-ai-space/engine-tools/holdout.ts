// Holdout error by stage of one or more evaluations against labelled data
// from train-wthor.cpp (records: P u64, O u64, target f32, meta u32; meta
// bit 31 marks a held-out game). RMSE is reported as evaluated and after the
// best linear rescaling per stage; slope = regression of target on eval.
// Usage: bun engine-tools/holdout.ts <data.bin> <every> <othello.ts[:{tuning}]>...
import { resolve } from "node:path";
import { STAGE_STARTS, stageOf } from "../client/src/patterns";

const [data, every, ...specs] = process.argv.slice(2);
const buf = await Bun.file(data!).arrayBuffer();
const view = new DataView(buf);
const engines = await Promise.all(specs.map(async (spec) => {
  const [, path, json] = /^(.*?)(?::(\{.*\}))?$/.exec(spec)!;
  const mod = await import(resolve(path!));
  return { spec, mod, tuning: { ...mod.ENGINE_TUNING, ...(json ? JSON.parse(json) : {}) } };
}));

for (const { spec, mod, tuning } of engines) {
  Object.assign(mod.ENGINE_TUNING, tuning);
  // Per stage: n, sum |e|, sum e^2, sum v^2, sum v*t, sum t^2.
  const acc = STAGE_STARTS.map(() => [0, 0, 0, 0, 0, 0]);
  let seen = 0;
  const board = new Int8Array(64);
  for (let o = 0; o < buf.byteLength; o += 24) {
    if (view.getUint32(o + 20, true) >>> 31 === 0 || seen++ % Number(every) !== 0) continue;
    let discs = 0;
    for (let sq = 0; sq < 64; sq++) {
      const word = (sq >> 5) * 4, bit = sq & 31;
      board[sq] = (view.getUint32(o + word, true) >>> bit) & 1
        ? 1 : (view.getUint32(o + 8 + word, true) >>> bit) & 1 ? 2 : 0;
      if (board[sq]) discs++;
    }
    const t = view.getFloat32(o + 16, true);
    const v = mod.evaluate(board, 1) / 100;
    const a = acc[stageOf(discs)]!;
    a[0]!++; a[1]! += Math.abs(t - v); a[2]! += (t - v) ** 2;
    a[3]! += v * v; a[4]! += v * t; a[5]! += t * t;
  }
  console.log(`\n${spec}`);
  const total = acc.reduce((s, a) => s.map((x, i) => x + a[i]!), [0, 0, 0, 0, 0, 0]);
  [...acc, total].forEach(([n, ab, sq, vv, vt, tt], s) => {
    const slope = vt! / vv!;
    console.log(
      `${s < acc.length ? `discs>=${STAGE_STARTS[s]}` : "all"}`.padEnd(10), `n=${n}`.padEnd(9),
      `MAE ${(ab! / n!).toFixed(2)}  RMSE ${Math.sqrt(sq! / n!).toFixed(2)}  ` +
      `rescaled RMSE ${Math.sqrt((tt! - slope * vt!) / n!).toFixed(2)}  slope ${slope.toFixed(2)}`,
    );
  });
}
