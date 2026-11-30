# LB-013 — Cache ADC mapping scalars

Load invariant mapping values once in the ADC path; preserve alias guards and account for per-read plan/event operations.

Original stage: ADC 映射缓存. Job: 162259. Completed: 2026-11-16T19:19:32-05:00.
Complete update: 1.770502784644 s; throughput: 277616.05588146 tokens/s.
Implementation commit: 3a244620f8217b4d0f1a480d3623ec308009f913.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/MAPPING_CACHE_TRAINING_DECISION.json`; SHA256 `ed349b1cd75721e2e612687e47e717e79f53309c5b6c9815e44dc2bd97074c10`.
Exact original timing field: `candidate_seconds_including_amortized_final_flush`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-mapping-cache-training-g3-v2`.

- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_branch_select.inc`; SHA256 `c88f48905920aadd7cc2290762eb422b7440136daefeeae53cf1b7c62e501bd5`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_higher_owner.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_higher_owner.cu`; SHA256 `cbacf596a4e600baa072f0a74bc769ed5ecdbfd76265bd12a1ba1d3d79caf5a7`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_mapping_cache.cu`; SHA256 `39b3da1276e5b99b28db724c57777abd0a3e4e8e97431674a955a1771bfc7183`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_mapping_cache.inc`; SHA256 `092e8e2a47a25ba9ba7e53c1faef6cb44607f1e76dc81d38be2a6df809863a94`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_owner_partitions.cu`; SHA256 `4109894f7cbdcf978b9a0e95360779ea71ef361317364808dc61787814641d4b`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_owner_partitions.inc`; SHA256 `d5c6ecbca9091ea81babb0dca37b5b7f44680c47ef2365f972a83920c2932d92`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/gaussian_adc_wide_uniform.inc`; SHA256 `0fcbc8f119ad41d28d4b08d30f071c7f3823cf8448929c8c3763958afd61d2b6`.
- `src/rpucuda/cuda/runtime_performance/adc_math/higher_owner_partition_tables.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/higher_owner_partition_tables.inc`; SHA256 `470d5b3e98ba65b8fdbfb7b489aca8b3f0ae194bfa59b9838ce922190b9d30aa`.
- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/normal_radius_hybrid_sweep_frozen.cuh`; SHA256 `dbf31fc3d8a571edbf7431572cf57973d156a75f7cd81b5a30ef3d6590a76409`.
- `src/rpucuda/cuda/runtime_performance/adc_math/owner_partition_tables.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-mapping-cache-v1/owner_partition_tables.inc`; SHA256 `571735f5f8b5ac8e2e665c6c0ba8c9e090d49de44eea11ae1d689f84c950448a`.
- `src/rpucuda/cuda/runtime_performance/adc_owner_host/native_ephemeral.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-mapping-cache-native-ephemeral-v1/native_ephemeral.cpp`; SHA256 `597e76b592623e6453ecaa87ba1bd72ac954e806024f221cdb7ea3f3bdeaf096`.
- `tools/runtime_performance/controls/final_adc_owner_parts.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-mapping-cache-training-g3-v2/final_adc_owner_parts.py`; SHA256 `ec8ca2207bf87b4677c6ef97aa361f51841be647a855d674d22dc1bcb8f81d3a`.
- `tools/runtime_performance/controls/final_adc_mapping_cache_parts.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-mapping-cache-training-g3-v2/final_adc_mapping_cache_parts.py`; SHA256 `35ea5b11a405df035853e28d05c669813a7f948d7088667a3c87fdd55450ece1`.

The accepted eight-owner setting is a prerequisite from non-record job161128. Its sources and routing are preserved in this integration; the displayed high increase is not a clean single-factor mapping-cache effect.
