# Historical Tiny SAMP leaderboard

## Measurement contract

This is the **record-high envelope of the 25 displayed milestones in the 2026-11-20 figure**. It contains one baseline and 19 strict new highs. Fixed Tiny Llama 17M, one B300, FP32/math, b80 × GA6, G480, T1024; throughput = 491,520 tokens / complete-update seconds. Recorded final cleanup is included where available. Queue, initialization, evaluation, saving and full-training wall time are excluded.

**Each row-to-row increase describes the selected historical measurements.** Nodes/builds and some historical timing windows differ. The initial baseline uses a different steady-window length. Supporting improvements absent from the figure may lie between displayed rows. Each decision records its same-job bracketing and replication.

[The homepage leaderboard](../../README.md#historical-samp-tiny-on-b300) shows the baseline, record-high milestones, and prespecified confirmation.

## Evidence and implementation

- [Original plotted observations](evidence/figure-20261120/throughput-progress-data.json) and [figure](evidence/figure-20261120/sout-iteration-throughput.pdf)
- [Frozen machine-readable leaderboard](leaderboard.json) and [original decision evidence](evidence/)
- [AIHWKit implementation history on `auto-evolve`](https://github.com/Zhaoxian-Wu/aihwkit/tree/auto-evolve)
- [Job-to-commit map](commits.json), [source recovery plan](source-plan.json), and [historical validation](../../report/history/samp-source-recovery/)
- [Current qualified comparisons](../../README.md#qualified-comparisons)

Each implementation commit in the [homepage leaderboard](../../README.md#historical-samp-tiny-on-b300) links to the exact AIHWKit revision for that result. Per-technique notes link each job to the exact original timing field and archived source references. Run `python3 scripts/research.py check` from the research repository root to recompute the historical timing values and strict record envelope using only this checkout.
