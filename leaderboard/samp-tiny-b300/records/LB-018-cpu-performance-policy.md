# LB-018 — Request the CPU performance policy

Request the scheduler CPU performance policy consistently for every matched arm; this is an execution-setting optimization.

Original stage: 固定 CPU performance：第1轮. Job: 164862. Completed: 2026-11-17T11:11:25-05:00.
Complete update: 1.627283335260 s; throughput: 302049.42762556 tokens/s.
Implementation commit: d0163236fd878fe7b35be58af416a7db03e0344e.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/CPU_GOVERNOR_TRAINING_REPLICATION_DECISION.json`; SHA256 `18df50fa6cdafd414ff3ceb95717ba942d1464d8ccf5fd723efa1838ae60ac05`.
Exact original timing field: `matched_gates[0].seconds`. Evidence kind: `replicated_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-cpu-governor-training-g3-v3`.

- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/aux-build/dac_compact_aux.cu`; SHA256 `9e23ada57c44f3fbb691b2b29ca28563952c53a6ceb78d79f4e00185e6767986`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/aux-build/dac_compact_aux.inc`; SHA256 `467bd15f43227f9821a7bf22e397b023bf7a47fd349480a0ef1282083a53adfd`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/aux-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/dac_compact.cu`; SHA256 `e289fdfbd28a1f2be185cf0c674a1ce4f01cae8d84106c833bbca5ad64ead979`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/dac_compact.inc`; SHA256 `3d91f6a9b95344876eacdec4ce1f5b623adb2730a936e95daa936b30890ac8a3`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_math.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/dac_compact_math.inc`; SHA256 `f1dddf55c86427ed41058f39674fa46b14084a0ddc6e99b8d93b8ed63e86c21b`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_interval.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/prepared_dac_interval.cu`; SHA256 `31d87d6fdff2078ef7024f918cd5f6338a357d27861f4439bd97740dde98c7da`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_native_math.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/prepared_dac_native_math.cuh`; SHA256 `2722571ce4727c30adc615d5368776474f534d6bbbb0fe4926adf42aebbba681`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/prepared_dac_workspace.cu`; SHA256 `006b6571b2a80fdac45beb43b33d00ae743cb7e5de449eb4c2f2295391a32bf0`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/prepared_dac_workspace.inc`; SHA256 `8f8319d3fbf897ef5507c2c2004da62eddf20ccf44f33c2c855f024b49c29124`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/counter-build/dac_density_observer.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/counter-build/dac_density_observer.cu`; SHA256 `d51d73f95c9f3c45127f3ede03c43809d4e17410c4142bf17f2044c77ead6612`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/dac_compact_native.cpp`; SHA256 `9900232fe12e9fab617702954e91df4b6afdd3ce720b116e404daca8caae3fca`.
- `tools/runtime_performance/cpu_policy/driver.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-cpu-governor-training-g3-v3/driver.py`; SHA256 `7bd5ab01fd941d3bf08b3d78fbe8752c9aa33b1f1b963ce90b13f345bb696895`.
- `tools/runtime_performance/cpu_policy/step.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-cpu-governor-training-g3-v3/step.py`; SHA256 `22d72cd95d1817c32934c00ecdff20867d1518de3aa00b646833ae0b59230884`.
- `tools/runtime_performance/cpu_policy/g3.sbatch` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-cpu-governor-training-g3-v3/g3.sbatch`; SHA256 `df4cb981eb7d2b06d823021d5e41e0035323344c5977b1d22f788ea924205749`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/aux-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/core-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-ptxscan-native-v1/dac_compact_native.hpp`; SHA256 `6fbed4c0b5ba621ce15d688f80bca87a1b6a56008b43ae645c9bf9003332b3aa`.

The optimization is the Slurm CPU Performance request, verified/read back and restored for matched arms. PTX compaction was accepted before this point but its displayed confirmatory observation did not set a high; it is explicitly retained as a prerequisite, not attributed to CPU governor alone.
