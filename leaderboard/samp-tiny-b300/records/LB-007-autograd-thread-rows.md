# LB-007 — Scope row metadata to the autograd thread

Carry row information through the executing autograd thread and retain the original proof/admission and fallback checks.

Original stage: autograd 线程行作用域. Job: 139569. Completed: 2026-11-10T01:26:43-05:00.
Complete update: 2.430252839986 s; throughput: 202250.56089344 tokens/s.
Implementation commit: 99c1b3a5d8c782fbb27b2395abe2847345e0e38c.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_THREAD_ROWS_TRAINING_RESULTS.json`; SHA256 `222a5f0d5105b48248ac9d2989909ad1c325a3573398e40e6a59b8575d3cca5c`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-thread-rows-training-g3-v5`.

- `src/rpucuda/cuda/runtime_performance/common/flag_thread_rows.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/flag_thread_rows.cu`; SHA256 `2d436e6a48bee58b33e33a1f3e777036a11c9d1b69b9ff052ac8d556cc33ccc2`.
- `src/rpucuda/cuda/runtime_performance/common/thread_rows_bm_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/thread_rows_bm_hook.cpp`; SHA256 `4de7c3b74b29b6cfe5605d384ab74166cbc3c26a801a07a21aa19d132437854f`.
- `src/rpucuda/cuda/runtime_performance/common/flag_first_sparse_cached.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/flag_first_sparse_cached.cu`; SHA256 `93dbe0af2d31dd5a2bbe7a82597b02338d3d87211a6f6b16c6e64f6f2b0562ae`.
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_256.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/flag_sparse_256.cu`; SHA256 `6c58c3dafe4b61a1c1f4dbb09401838d9732c5f43bf0409ceeb689def47785d6`.
- `src/rpucuda/cuda/runtime_performance/common/bm_first_sparse_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/bm_first_sparse_io_hook.cpp`; SHA256 `f6f295a0de574986f474eacbd55e558b49eebcbb472dae8229c0aea8ca172150`.
- `tools/runtime_performance/controls/bm_thread_rows.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/bm_thread_rows.py`; SHA256 `7a4192b0edc419913ea2a400d6df25c5261f6b37cd74871e6314cecbc1497660`.
- `tools/runtime_performance/controls/bm_flags.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/bm_flags.py`; SHA256 `bb81f1b0412ff3f0e3d8b09b9da1beb0cff001e58816d442bcd63f9ae021abd5`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/rng_jump_plan.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/rng_jump_plan.py`; SHA256 `c51504f6899751249667fd4ebe48c22bfbe9d7a180a58e7421a4094df19aa1da`.
- `tools/runtime_performance/controls/prove_xorwow_jump.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/prove_xorwow_jump.py`; SHA256 `c1169e1a8e70cde4657f3ad89e73ff448387e802ebf356d076e1956395c2ba72`.
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/flag_certified.cu`; SHA256 `669871fd4a4b3c3c2a243e36e1dcbb07a8c1afeb871675a351bc3dfffa94543e`.
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-thread-rows-training-g3-v5/flag_only.cu`; SHA256 `2196061779da74a649b2dea350777bc0029ffc1b10ff7fd6c0e6730e3aaa36b7`.


