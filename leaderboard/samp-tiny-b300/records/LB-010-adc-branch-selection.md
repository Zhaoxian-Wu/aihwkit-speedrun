# LB-010 — Optimize ADC branch selection

Select the qualified ADC variant 8 while retaining the original physical conversion and native fallback.

Original stage: ADC 分支优化. Job: 159874. Completed: 2026-11-15T23:48:45-05:00.
Complete update: 1.946058989997 s; throughput: 252571.99423369 tokens/s.
Implementation commit: 8c7e7276aef566ab53232ab174842cf450aa9d53.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/BRANCH_ADC_PARALLEL_TRAINING_DECISION.json`; SHA256 `dee2d37b9575c28ccce8388a86f4d254ad2ed73b1c88709d701d948f2582b654`.
Exact original timing field: `candidate_complete_update_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-branch-adc-parallel-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/adc_host/bm_bounded_sharded.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/bm_bounded_sharded.cpp`; SHA256 `3f386b795a8152c7fa11df416cbf173dcaf88110a3c6bbbe2d2dab4768914349`.
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_continuation.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/bounded_sharded_continuation.cu`; SHA256 `62267275881f65970498120fbe34ede4c9b69045aa556924cd1ff492bbeee2c6`.
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_math.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/bounded_sharded_math.cuh`; SHA256 `8f378f7711f2fdb3857261777cfc77349c4adf83bb7f0672467ce40f09551248`.
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_pipeline.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/bounded_sharded_pipeline.cpp`; SHA256 `0226917570b7a459a8e7c42bee483f744ccd83db9367ce81fde674cef0cf57af`.
- `src/rpucuda/cuda/runtime_performance/adc_host/final_adc_native_host.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/final_adc_native_host.inc`; SHA256 `cef873219ca180d8ab5ee402a10e039e36a9678c142c8a8fb5b9b25cb68d2911`.
- `src/rpucuda/cuda/runtime_performance/adc_host/first_native_partial_api.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/first_native_partial_api.h`; SHA256 `2acc82a124ce0cb195357073eaf985b769fe2163cc087914af6db225149cba0b`.
- `src/rpucuda/cuda/runtime_performance/adc_host/first_native_partial_host.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/first_native_partial_host.inc`; SHA256 `5538bc77a96a8c4ccab73832b33dfc1347352a4f552d87ee19abfeb434aa3476`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-branch-select-v1/gaussian_adc_branch_select.cu`; SHA256 `d9f5dc4036121a01b653201cf9b025af20ecfbb7c9d1557a074779b46fff1822`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-branch-select-v1/gaussian_adc_branch_select.inc`; SHA256 `c88f48905920aadd7cc2290762eb422b7440136daefeeae53cf1b7c62e501bd5`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-branch-select-v1/gaussian_adc_wide_uniform.inc`; SHA256 `0fcbc8f119ad41d28d4b08d30f071c7f3823cf8448929c8c3763958afd61d2b6`.
- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-branch-select-v1/normal_radius_hybrid_sweep_frozen.cuh`; SHA256 `dbf31fc3d8a571edbf7431572cf57973d156a75f7cd81b5a30ef3d6590a76409`.
- `tools/runtime_performance/controls/first_native_branch_final_adc.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/first_native_branch_final_adc.py`; SHA256 `4768c025dd0282423ea0f8ad0178a258bf9948c3a2072ba85e9ff98b780485bb`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/row_reuse.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/row_reuse.py`; SHA256 `ea91cd7016369fbcc1ddad362721ee85f5cb741171657f071aae44e0e7de1c03`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/rng_jump_plan.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/rng_jump_plan.py`; SHA256 `c51504f6899751249667fd4ebe48c22bfbe9d7a180a58e7421a4094df19aa1da`.
- `tools/runtime_performance/controls/prove_xorwow_jump.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/prove_xorwow_jump.py`; SHA256 `c1169e1a8e70cde4657f3ad89e73ff448387e802ebf356d076e1956395c2ba72`.
- `tools/runtime_performance/controls/final_adc_branch_native.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-branch-adc-parallel-training-g3-v1/final_adc_branch_native.py`; SHA256 `9b9ef736816c98e246cb0a44eef62ed49b08d132261b7570a9c98068873f9db3`.
- `src/rpucuda/cuda/runtime_performance/adc_host/sharded_repair_plan.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/sharded_repair_plan.hpp`; SHA256 `3c67adcf117ee4b92fdbbd7004de9ba6e3ecfec2f461d9bdc5f29f0b815ad702`.
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_policy.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-branch-final-adc-native-v1/bounded_sharded_policy.hpp`; SHA256 `2c5b12bcf9329e71a3c2edf49c636d431ac94ea96402ab8ebf4e6c41281ed871`.


