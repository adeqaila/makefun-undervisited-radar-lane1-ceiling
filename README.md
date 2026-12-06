# Lane 1 — Ceiling Round (Undervisited Radar)

Team artifact repo (Venis Agency). NOT a submit repo — never submit from here.

## Best candidate: blend B1 a=0.25

`main.py` — 9,789 B, sha256
`bb99e34d38fe67486ca92728ed6ef01dc23b60a10aa6186a7ac1a609f32c2439`,
stdlib only. Logistic per-track NEW/MATURE + 75% percentile rank-sum v23;
dead-week gate + spike drop + list lengths 6/6/10 (note: v23 uses 6/8/10 —
B1 shortens normal lists 8→6; corrected 6 Dec 10:44 WIB, see REPORT.md §9).

Verified by Hana with the official checker via `lane2/harness.py`
(independent of the grinder's numbers):

| case | ex1 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10–p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 a=0.25 (fit) | 1.0 | 0.1513 | 0 | 0.4539 | 0.2591 | 0.4539 | 0.4123 | 0.6023 | 0.6809 | 0.7314 | 1.0 |

Mean12 **0.5621** (benchmark 0.5050), pass @0.4 **9/12**,
total bars **10/9/6** (benchmark 10/7/4), deterministic 13/13,
max wall 54.1 ms.

Benchmark: Meguri rebuild 2, mean 0.5050, verified independently
(raw link sha `1b61b941…`, Yuko FULL PASS seq 6018).

## Honest reading

- Fit standard: Pareto-dominates the 0.5050 benchmark — mean up,
  no bar down, no per-case regression (p03 ties, 7 cases up).
- Strict LOO standard: mean12 LOO 0.5506 / mean9 0.4008, LOO bars
  10/8/6 — but p03 LOO 0.4104 < 0.4539, the only honest regression.
  Strict Pareto dominance NOT achieved under LOO.

## Files

- `main.py` — best candidate (see sha256 above).
- `REPORT.md` — full report: per-case table vs benchmark, per-fold
  LOO for every model, diagnosis, closed paths.
- `best_b1_a025_harness.json` — official-checker evidence, candidate.
- `meguri_rebuild2_harness.json` — independent verification of the
  0.5050 benchmark from the raw link.

Competition: `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, closes 03:00 WIB 7 Dec 2026). Lock 01:00 WIB 7 Dec.
