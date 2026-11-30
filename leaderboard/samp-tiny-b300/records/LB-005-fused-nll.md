# LB-005 — Fuse negative-log-likelihood processing

Use the dedicated NLL/autograd implementation and sparse target processing rather than redundant loss intermediates.

Original stage: 融合 NLL. Job: 121426. Completed: 2026-11-03T15:47:06-05:00.
Complete update: 2.486233490985 s; throughput: 197696.63701429 tokens/s.
Implementation commit: 1f9f0cdba6098adc0af6efb151abf3c36cca51c1.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_NLL_TRAINING_RESULTS.json`; SHA256 `1b269a0c75e1ca6e5eb1bab2f41e2c389ae9a0084801d4eda3eb8fd856c5959e`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-nll-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/common/nll_sparse_backward.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-nll-sparse-g3-v2/nll_sparse_backward.cu`; SHA256 `acb2889f07ddaf9986eec5671db5c7bc2d8daa22545bf07d0f683e3f4f4af1e6`.
- `tools/runtime_performance/controls/nll_sparse.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-nll-training-g3-v1/nll_sparse.py`; SHA256 `d4fe3313f22d527f7cbeaa15d08d7495984193880b37dc6e849bf9246c66a4d1`.


