# LB-006 — Fuse loss row statistics

Compute the needed loss statistics in the specialized row kernel and use the corresponding model/autograd wrapper.

Original stage: 融合 loss 行统计. Job: 129266. Completed: 2026-11-09T11:25:56-05:00.
Complete update: 2.462110818014 s; throughput: 199633.58123595 tokens/s.
Implementation commit: cdf5bbb1ce9a604eecbe253d7c66156d023c1d39.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_NLL_ROW_STATS_TRAINING_RESULTS.json`; SHA256 `c5f5dc7a526386fff66265f0a93213e28491e9ba3ddfd67266350fcbdf4f506b`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-nll-row-stats-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/common/nll_row_stats.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-nll-row-stats-training-g3-v1/nll_row_stats.cu`; SHA256 `85951edbe9d803e4ba9612814fa425fa9e6c53b70a46e401195bc0885d532dc8`.
- `tools/runtime_performance/controls/nll_row_stats_model.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-nll-row-stats-training-g3-v1/nll_row_stats_model.py`; SHA256 `b2d6e0ea586f78dc107289852491e3d67bde3567239697616bfd5ac4e5b05ee3`.


