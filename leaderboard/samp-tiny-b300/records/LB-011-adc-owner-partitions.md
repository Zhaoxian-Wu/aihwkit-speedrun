# LB-011 — Partition ADC RNG owners

Partition work by RNG ownership and use the qualified owner plan while preserving the original random-stream mapping.

Original stage: ADC 随机数 owner 分区. Job: 160123. Completed: 2026-11-16T01:32:18-05:00.
Complete update: 1.859733472986 s; throughput: 264295.93656283 tokens/s.
Implementation commit: 54b1369534366e189f41883b8405cddee39cb64a.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/OWNER_PARTITION_TRAINING_DECISION.json`; SHA256 `869cf9e3fcfae0c43aac4aaf1a6b789b2bdff44036d3916fb8ceb207e2cb16cc`.
Exact original timing field: `candidate_complete_update_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-owner-partition-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/normal_radius_hybrid_sweep_frozen.cuh`; SHA256 `dbf31fc3d8a571edbf7431572cf57973d156a75f7cd81b5a30ef3d6590a76409`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/gaussian_adc_wide_uniform.inc`; SHA256 `0fcbc8f119ad41d28d4b08d30f071c7f3823cf8448929c8c3763958afd61d2b6`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/gaussian_adc_branch_select.inc`; SHA256 `c88f48905920aadd7cc2290762eb422b7440136daefeeae53cf1b7c62e501bd5`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/gaussian_adc_owner_partitions.cu`; SHA256 `4109894f7cbdcf978b9a0e95360779ea71ef361317364808dc61787814641d4b`.
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/gaussian_adc_owner_partitions.inc`; SHA256 `d5c6ecbca9091ea81babb0dca37b5b7f44680c47ef2365f972a83920c2932d92`.
- `src/rpucuda/cuda/runtime_performance/adc_math/owner_partition_tables.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-gaussian-adc-owner-partitions-v3/owner_partition_tables.inc`; SHA256 `571735f5f8b5ac8e2e665c6c0ba8c9e090d49de44eea11ae1d689f84c950448a`.
- `src/rpucuda/cuda/runtime_performance/adc_owner_host/native_ephemeral.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-owner-partition-native-ephemeral-v2/native_ephemeral.cpp`; SHA256 `80435affed755dad469f6c8ee3f92c9092349d801fab6da2e9dab3e2fc8b7bd9`.
- `tools/runtime_performance/controls/final_adc_owner_native.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-owner-partition-training-g3-v1/final_adc_owner_native.py`; SHA256 `5a5abdc5cec484d85a372ca844e723ac89965aa4cdcbf942f4bf56bc18ca97df`.


