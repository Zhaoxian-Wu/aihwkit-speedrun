# LB-019 — Scan adjacent elements for classification

Use the qualified adjacent-element classifier with the existing row-flag/native bridge and retain the old scan as fallback.

Original stage: 相邻元素分类扫描：第1轮. Job: 169853. Completed: 2026-11-19T12:26:04-05:00.
Complete update: 1.616397329008 s; throughput: 304083.65021340 tokens/s.
Implementation commit: db991b16330d8c817dde9a20ff223de91b13eed5.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/CURRENT_BEST_COMPLETE_UPDATE.json`; SHA256 `357768f4aa41c82028d10777082d1cee3fb989b0808c7f73cc6a61da120f3932`.
Exact original timing field: `replicated_matched_gates[0].seconds`. Evidence kind: `replicated_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-cached-adjacent-training-g3-v7`.

- `src/rpucuda/cuda/runtime_performance/classifier/bm_first_sparse_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/bm_first_sparse_io_hook.cpp`; SHA256 `f6f295a0de574986f474eacbd55e558b49eebcbb472dae8229c0aea8ca172150`.
- `src/rpucuda/cuda/runtime_performance/classifier/cached_adjacent_native.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/cached_adjacent_native.inc`; SHA256 `d0695aab9be154eb61301edd77f57c631a870623dd125fff790122292688bd13`.
- `src/rpucuda/cuda/runtime_performance/classifier/cached_parallel_native.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/cached_parallel_native.inc`; SHA256 `2649b5fbb596b0ab8df716d65d27f4f2a9cbdc58f77e30fda9f7d655ce2f8b71`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_certified.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_certified.cu`; SHA256 `669871fd4a4b3c3c2a243e36e1dcbb07a8c1afeb871675a351bc3dfffa94543e`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_first_sparse_cached.cu`; SHA256 `93dbe0af2d31dd5a2bbe7a82597b02338d3d87211a6f6b16c6e64f6f2b0562ae`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached_adjacent.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_first_sparse_cached_adjacent.cu`; SHA256 `69d59d4e8e49a93fd68ef8f2db22bc01da92d472e28821405045d1b6cf796449`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached_parallel.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_first_sparse_cached_parallel.cu`; SHA256 `ac56afdde2b038633ef13ac1d4c3497c6ce9eaf0f11defb8206193ab689220bd`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_only.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_only.cu`; SHA256 `2196061779da74a649b2dea350777bc0029ffc1b10ff7fd6c0e6730e3aaa36b7`.
- `src/rpucuda/cuda/runtime_performance/classifier/flag_sparse_256.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-cached-adjacent-native-v1/flag_sparse_256.cu`; SHA256 `6c58c3dafe4b61a1c1f4dbb09401838d9732c5f43bf0409ceeb689def47785d6`.
- `tools/runtime_performance/controls/bm_thread_rows_cached_parallel.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-cached-adjacent-training-g3-v7/bm_thread_rows_cached_parallel.py`; SHA256 `7d4a0162114eff52f958b00b6ec4df9eaaeeeecc225fd339fe6fcae50e9fcc59`.
- `tools/runtime_performance/controls/cached_parallel_native.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-cached-adjacent-training-g3-v7/cached_parallel_native.py`; SHA256 `f57d087c95917f8fb5b3d6238125db8be97cb8bb82da02f149128b24747db158`.

Uses the accepted adjacent classifier and keeps all existing ADC/DAC/loss paths. First-replicate envelope high is 304083.650213 tokens/s; the fixed second headline remains job169878, 288969.409760 tokens/s.
