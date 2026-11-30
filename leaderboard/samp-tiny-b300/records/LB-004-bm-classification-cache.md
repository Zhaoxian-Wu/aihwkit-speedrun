# LB-004 — Cache BM row classification

Retain row-classification results and use them in later BM work with the original fallback path.

Original stage: 缓存 BM 分类. Job: 121291. Completed: 2026-11-03T15:12:58-05:00.
Complete update: 2.677037091984 s; throughput: 183605.97298849 tokens/s.
Implementation commit: a249d063f9ada08e5fded6e812e51da7bc59867c.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_BM_CACHED_TRAINING_RESULTS.json`; SHA256 `9df1f0601943852036fbdfe849fa39ec32c8a63e90fee71a8c2ed27d5bebcc44`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-bm-cached-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/common/bm_cached_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_cached_io_hook.cpp`; SHA256 `c2418056a2d7f31ff14b66fed519ca7bc83ef8a65a96fb735a35fb6b2a10664e`.
- `src/rpucuda/cuda/runtime_performance/common/flag_cached_classification.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_cached_classification.cu`; SHA256 `0140ffb49644dc349ba5c5f1950307cbe9f11dda3966554148384b255dc49b46`.
- `src/rpucuda/cuda/runtime_performance/common/row_reuse_flags_view.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/row_reuse_flags_view.cpp`; SHA256 `383f543285c5d02f731247c543351956a2e50dafebff2875a823b9b6f12589e3`.
- `tools/runtime_performance/controls/row_reuse.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/row_reuse.py`; SHA256 `ea91cd7016369fbcc1ddad362721ee85f5cb741171657f071aae44e0e7de1c03`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/bm_flags.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_flags.py`; SHA256 `23adf23cbd481cc3f08b548d15ce77831dbd00743c581190c3a28827d774e1f9`.
- `tools/runtime_performance/controls/bm_acceleration.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_acceleration.py`; SHA256 `5de5665ed8c7da7da5e97e627ef68682b9e02b99b1f0a4500cd337d497091204`.
- `tools/runtime_performance/controls/rng_jump_plan.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/rng_jump_plan.py`; SHA256 `c51504f6899751249667fd4ebe48c22bfbe9d7a180a58e7421a4094df19aa1da`.
- `tools/runtime_performance/controls/prove_xorwow_jump.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/prove_xorwow_jump.py`; SHA256 `c1169e1a8e70cde4657f3ad89e73ff448387e802ebf356d076e1956395c2ba72`.
- `tools/runtime_performance/controls/bm_cached.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_cached.py`; SHA256 `dddcfaa1e6234ebf1cd659a8732c68caea81e0b8f8014be73b36cf8d4200c972`.
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_no_index.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_sparse_no_index.cu`; SHA256 `21dc4831ddcc80d49feb6d4ce2181b3b29ea9fa742477963484757ee49fc5b73`.
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_certified.cu`; SHA256 `669871fd4a4b3c3c2a243e36e1dcbb07a8c1afeb871675a351bc3dfffa94543e`.
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_only.cu`; SHA256 `2196061779da74a649b2dea350777bc0029ffc1b10ff7fd6c0e6730e3aaa36b7`.


