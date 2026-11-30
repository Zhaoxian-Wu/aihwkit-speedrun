# LB-002 — Reuse bound-management retry work

Reuse certified retry information and sparse flag processing while preserving original retry decisions and RNG progression.

Original stage: BM 重试路径优化. Job: 120788. Completed: 2026-11-03T13:28:11-05:00.
Complete update: 3.453418529476 s; throughput: 142328.53498779 tokens/s.
Implementation commit: 1d57d4b9af885b52eb51fe01a5a52265bf0a67a2.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_BM_ACCELERATION_TRAINING_RESULTS.json`; SHA256 `db589f65a8c171ed7f45ad5aa1532de60d945bfd78eb5de9f11b3a8be6ebefa0`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-bm-acceleration-training-g3-v2`.

- `src/rpucuda/cuda/runtime_performance/common/bm_acceleration_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/bm_acceleration_io_hook.cpp`; SHA256 `60627a969c8e08e9486aedcd17d0e4c121642f5d90e318012195b9f029882c2b`.
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_no_index.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_sparse_no_index.cu`; SHA256 `21dc4831ddcc80d49feb6d4ce2181b3b29ea9fa742477963484757ee49fc5b73`.
- `tools/runtime_performance/controls/rng_jump_plan.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/rng_jump_plan.py`; SHA256 `c51504f6899751249667fd4ebe48c22bfbe9d7a180a58e7421a4094df19aa1da`.
- `tools/runtime_performance/controls/prove_xorwow_jump.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/prove_xorwow_jump.py`; SHA256 `c1169e1a8e70cde4657f3ad89e73ff448387e802ebf356d076e1956395c2ba72`.
- `tools/runtime_performance/controls/bm_flags.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/bm_flags.py`; SHA256 `c62260cd3f317df5be5471d26735ed5e16d239ec4d1a241ed16264fac286a52d`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/bm_acceleration.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-acceleration-training-g3-v2/bm_acceleration.py`; SHA256 `f566bf24e56a58135a2b8d29468d59bbcdd894ede37c1d54781b3cc4fbe43c55`.
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_certified.cu`; SHA256 `669871fd4a4b3c3c2a243e36e1dcbb07a8c1afeb871675a351bc3dfffa94543e`.
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-bm-cached-training-g3-v1/flag_only.cu`; SHA256 `2196061779da74a649b2dea350777bc0029ffc1b10ff7fd6c0e6730e3aaa36b7`.


