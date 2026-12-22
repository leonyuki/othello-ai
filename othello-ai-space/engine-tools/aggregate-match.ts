// Aggregate match.ts JSON summary lines from log files.
// Usage: bun engine-tools/aggregate-match.ts <logFile...>
import { eloFromScore, scoreCI } from "./common";

const scores: number[] = [];
let label = "";
for (const file of process.argv.slice(2)) {
  const text = await Bun.file(file).text();
  for (const line of text.split("\n")) {
    if (!line.startsWith("{")) continue;
    const r = JSON.parse(line) as { a: string; b: string; scores: number[]; timeMs: number };
    label = `${r.a} vs ${r.b} @${r.timeMs}ms`;
    scores.push(...r.scores);
  }
}
const { mean, half } = scoreCI(scores);
const wins = scores.filter((s) => s === 1).length;
const draws = scores.filter((s) => s === 0.5).length;
const losses = scores.filter((s) => s === 0).length;
console.log(
  `${label}: games=${scores.length} W${wins} D${draws} L${losses} ` +
  `scoreRate=${mean.toFixed(3)} ±${half.toFixed(3)} (95% CI) ` +
  `Elo=${eloFromScore(mean).toFixed(0)} [${eloFromScore(Math.max(0.001, mean - half)).toFixed(0)}, ${eloFromScore(Math.min(0.999, mean + half)).toFixed(0)}]`,
);
