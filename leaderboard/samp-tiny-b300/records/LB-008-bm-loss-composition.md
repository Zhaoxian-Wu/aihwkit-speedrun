# LB-008 — Compose BM with row-statistics loss

Enable the already qualified BM path and row-statistics loss together through the exact model-module composition.

Original stage: BM 与 loss 组合优化. Job: 149264. Completed: 2026-11-12T12:19:22-05:00.
Complete update: 2.336970151497 s; throughput: 210323.61054557 tokens/s.
Implementation commit: a5aafc7d1dbf633f515ed1f9f8316df95f41682e.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_COMBINED_BM_LOSS_TRAINING_RESULTS.json`; SHA256 `22078e9ed512f0fcc8861574412a6d1d608cc159cd71457e131bfb7885e7718b`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-combined-bm-loss-training-g3-v2`.

- `tools/runtime_performance/controls/run_combined_bm_loss_gate.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-combined-bm-loss-training-g3-v2/run_combined_bm_loss_gate.py`; SHA256 `a4825d7f28820746109b6c5c7ba14bc1598fc5fb694a562735d5a3e9937c5a9e`.
- `tools/runtime_performance/controls/receipt_exit_observer.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-combined-bm-loss-training-g3-v2/receipt_exit_observer.py`; SHA256 `32d11e6224876838bb8f90f71113f5e6708348dd591e19e82ec214d5687d3d70`.
- `tools/runtime_performance/controls/nll_row_stats_model.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-combined-bm-loss-training-g3-v2/nll_row_stats_model.py`; SHA256 `b2d6e0ea586f78dc107289852491e3d67bde3567239697616bfd5ac4e5b05ee3`.

This is one composition/integration feature: the already qualified BM/thread-row and row-statistics loss paths are enabled together. It is not claimed to introduce a new independent CUDA arithmetic algorithm.
