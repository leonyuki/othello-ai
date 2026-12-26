// Dump the quantized linear weights of client/src/pattern-weights.ts (or the
// file given) as float32 discs for train-nn.cpp.
// Usage: bun engine-tools/dump-linear.ts <out.bin> [pattern-weights.ts]
import { resolve } from "node:path";
import { PATTERN_CLASSES, NUM_STAGES } from "../client/src/patterns";
const w = await import(resolve(process.argv[3] ?? "client/src/pattern-weights.ts"));
const bin = Buffer.from(w.PATTERN_WEIGHTS_B64, "base64");
const out: number[] = [];
let at = 0;
for (let s = 0; s < NUM_STAGES; s++) {
  PATTERN_CLASSES.forEach((pc, c) => {
    for (let i = 0; i < pc.storeSize; i++) out.push(bin.readInt8(at++) * w.PATTERN_SCALES[s][c]);
  });
  out.push(...w.MOBILITY_TABLE[s], ...w.POTENTIAL_TABLE[s], ...w.TEMPO_BIAS[s]);
}
await Bun.write(process.argv[2]!, Float32Array.from(out));
