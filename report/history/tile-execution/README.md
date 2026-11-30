# Tile execution evidence

In the matched Tiny b40 × GA12 RTX 5090 comparison, stable update medians were 4.001 s for unpartitioned execution and 4.052 s for 128-wide tiles. The partitioned arm lowered allocated memory from 23.86 to 16.71 GiB. Both arms used the compact checkpoint path. The 14-update wall times were 88.28 s and 93.66 s and include evaluation and saving. [Tiny b40 samples](tiny-b40-compact-matched.json) · [Run log](tiny-b40-compact-matched.log)

The 7-bit and 16-bit checkpoint comparisons and a continuation from checkpoint accompany the timings. Budget projections are recorded separately from observations. [Checkpoint log](checkpoint-bits.log) · [Continuation audit](compact-resume-audit.json) · [Budget estimate](tiny-b40-budget-estimate.json)

The [Medium b16 comparison](medium-b16-g512.json) and [Tiny b8 comparison](tiny-b8-large-sparse-ab.json) use different batch, tiling, or update configurations. [Benchmark setup](../../../benchmarks/tile_execution/)
