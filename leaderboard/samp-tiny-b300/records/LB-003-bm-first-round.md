# LB-003 — Reuse first-round BM preparation

Bind prepared input ownership and reuse first-round preparation within the controlled native read scope.

Original stage: 首轮 BM 准备复用. Job: 120888. Completed: 2026-11-03T13:54:07-05:00.
Complete update: 3.351885270502 s; throughput: 146639.86393735 tokens/s.
Implementation commit: e8374dbae73da53830dd7b033d3feea00493424b.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_BM_WARM0_TRAINING_RESULTS.json`; SHA256 `74c30f1009d34e6e6329b18154710e18187b70987518ff070cdf47e2d358f2c2`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-bm-warm0-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/common/bm_warm0_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_warm0_io_hook.cpp`; SHA256 `cabc8bd3ad974bf10100229119205d31ff54d5e20c9390487838d5e9ce998b34`.
- `tools/runtime_performance/controls/bm_flags.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/bm_flags.py`; SHA256 `2e11f698726f42e8ef53ed48e39223e9dfd232526d5041ccb08a7ee98f35da6c`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/bm_acceleration.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/bm_acceleration.py`; SHA256 `12a58072623e122065c0e4311928f003f918c6ba3743f4137ff585f47f3c2b7f`.
- `tools/runtime_performance/controls/rng_jump_plan.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/rng_jump_plan.py`; SHA256 `c51504f6899751249667fd4ebe48c22bfbe9d7a180a58e7421a4094df19aa1da`.
- `tools/runtime_performance/controls/prove_xorwow_jump.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/prove_xorwow_jump.py`; SHA256 `c1169e1a8e70cde4657f3ad89e73ff448387e802ebf356d076e1956395c2ba72`.
- `tools/runtime_performance/controls/bm_warm0_model.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/bm_warm0_model.py`; SHA256 `06189ddbc0193b46bed6913a7c287177b4520304368b2bf55402d67c94858e45`.
- `tools/runtime_performance/controls/bm_warm0.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-warm0-training-g3-v1/bm_warm0.py`; SHA256 `877e421ddd94d5353095ee2474e7e7e79d7d6638debbba7e22d7593c477836dd`.


