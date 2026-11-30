# LB-014 — Reuse Gaussian-noise trigonometric results

Reuse the qualified SDK trigonometric results without replacing the Gaussian generator or changing its RNG mapping.

Original stage: 噪声三角函数复用. Job: 162350. Completed: 2026-11-16T19:45:02-05:00.
Complete update: 1.767293011258 s; throughput: 278120.26464705 tokens/s.
Implementation commit: 88326b1f222d6083ee9fa414cb9333e470880ff1.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/TRIG_REUSE_TRAINING_DECISION.json`; SHA256 `a2b1ea2efe476a69ffb333f19b884b52d9d94ee74d1863bd13e36929b85c53ff`.
Exact original timing field: `candidate_seconds_including_amortized_final_flush`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-trig-reuse-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_branch_select.inc`; SHA256 `c88f48905920aadd7cc2290762eb422b7440136daefeeae53cf1b7c62e501bd5`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_higher_owner.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_higher_owner.cu`; SHA256 `cbacf596a4e600baa072f0a74bc769ed5ecdbfd76265bd12a1ba1d3d79caf5a7`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_mapping_cache.cu`; SHA256 `39b3da1276e5b99b28db724c57777abd0a3e4e8e97431674a955a1771bfc7183`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_mapping_cache.inc`; SHA256 `092e8e2a47a25ba9ba7e53c1faef6cb44607f1e76dc81d38be2a6df809863a94`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_owner_partitions.cu`; SHA256 `4109894f7cbdcf978b9a0e95360779ea71ef361317364808dc61787814641d4b`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_owner_partitions.inc`; SHA256 `d5c6ecbca9091ea81babb0dca37b5b7f44680c47ef2365f972a83920c2932d92`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_trig_reuse.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_trig_reuse.cu`; SHA256 `237a70cd5499239bd78610183f11a6cce77429ff58fd77e76b2c07b687501098`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_trig_reuse.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_trig_reuse.inc`; SHA256 `1af44177ef7695df6768d25284c52dbc86163e9cb306d4e7776c900fd1d5c981`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/gaussian_adc_wide_uniform.inc`; SHA256 `0fcbc8f119ad41d28d4b08d30f071c7f3823cf8448929c8c3763958afd61d2b6`.
- `src/rpucuda/cuda/runtime_performance/adc_math/higher_owner_partition_tables.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/higher_owner_partition_tables.inc`; SHA256 `470d5b3e98ba65b8fdbfb7b489aca8b3f0ae194bfa59b9838ce922190b9d30aa`.
- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/normal_radius_hybrid_sweep_frozen.cuh`; SHA256 `dbf31fc3d8a571edbf7431572cf57973d156a75f7cd81b5a30ef3d6590a76409`.
- `src/rpucuda/cuda/runtime_performance/adc_math/owner_partition_tables.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-trig-reuse-v1/owner_partition_tables.inc`; SHA256 `571735f5f8b5ac8e2e665c6c0ba8c9e090d49de44eea11ae1d689f84c950448a`.
- `src/rpucuda/cuda/runtime_performance/adc_owner_host/native_ephemeral.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-trig-reuse-native-ephemeral-v1/native_ephemeral.cpp`; SHA256 `cf281e9aebcdffadc616c77aead767ffa5fc2b9eac492edf4dd34af945930b45`.
- `tools/runtime_performance/controls/final_adc_trig_reuse_parts.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-trig-reuse-training-g3-v1/final_adc_trig_reuse_parts.py`; SHA256 `dec65e7523f87dc361ff8283c1d779aa9c9547f49b60b84022759e20f6c38801`.


