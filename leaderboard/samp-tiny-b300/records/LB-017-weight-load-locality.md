# LB-017 — Improve weight-load locality

Use the qualified weight-load L2 locality hint in the compacted auxiliary path.

Original stage: 权重读取局部性. Job: 164195. Completed: 2026-11-17T07:29:30-05:00.
Complete update: 1.647374167815 s; throughput: 298365.73232896 tokens/s.
Implementation commit: 843cad566dc7345ef68716314d612cdc7589dff2.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/CURRENT_BEST_COMPLETE_UPDATE_BEFORE_PTXSCAN_164452.json`; SHA256 `7dbe8a54cf1206f8e8315f8eeeffa78f20364912b14f7687e3fbe4dc65aa5365`.
Exact original timing field: `seconds_including_amortized_compact_and_DAC_final_cleanup`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-dac-weightcache-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/aux-build/dac_compact_aux.cu`; SHA256 `9e23ada57c44f3fbb691b2b29ca28563952c53a6ceb78d79f4e00185e6767986`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/aux-build/dac_compact_aux.inc`; SHA256 `467bd15f43227f9821a7bf22e397b023bf7a47fd349480a0ef1282083a53adfd`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/aux-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/dac_compact.cu`; SHA256 `e289fdfbd28a1f2be185cf0c674a1ce4f01cae8d84106c833bbca5ad64ead979`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/dac_compact.inc`; SHA256 `fc97575fe0a41af27928f424373feedaf878534e65d92694607261221cc21beb`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_math.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/dac_compact_math.inc`; SHA256 `f1dddf55c86427ed41058f39674fa46b14084a0ddc6e99b8d93b8ed63e86c21b`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_interval.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/prepared_dac_interval.cu`; SHA256 `31d87d6fdff2078ef7024f918cd5f6338a357d27861f4439bd97740dde98c7da`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_native_math.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/prepared_dac_native_math.cuh`; SHA256 `2722571ce4727c30adc615d5368776474f534d6bbbb0fe4926adf42aebbba681`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/prepared_dac_workspace.cu`; SHA256 `006b6571b2a80fdac45beb43b33d00ae743cb7e5de449eb4c2f2295391a32bf0`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/prepared_dac_workspace.inc`; SHA256 `8f8319d3fbf897ef5507c2c2004da62eddf20ccf44f33c2c855f024b49c29124`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/counter-build/dac_density_observer.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/counter-build/dac_density_observer.cu`; SHA256 `d51d73f95c9f3c45127f3ede03c43809d4e17410c4142bf17f2044c77ead6612`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/dac_compact_native.cpp`; SHA256 `9900232fe12e9fab617702954e91df4b6afdd3ce720b116e404daca8caae3fca`.
- `tools/runtime_performance/controls/dac_weightcache_model_controls.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-weightcache-training-g3-v1/dac_weightcache_model_controls.py`; SHA256 `d493676b58767ddd28a7a60ced626b0e3d5d0de1ec413a03cf39023980e00db7`.
- `tools/runtime_performance/controls/dac_compact_native.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-weightcache-training-g3-v1/dac_compact_native.py`; SHA256 `f2064c3f6d3b0a72ac916e4adb88dcc087ef46616f0e57193bb7c325f53f37dd`.
- `tools/runtime_performance/controls/dac_weightcache_native_dependency_proof.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-weightcache-training-g3-v1/dac_weightcache_native_dependency_proof.py`; SHA256 `6ae2db32c086d6531ca76148400ed2b932043184640c7589aa52b926d49525d7`.
- `tools/runtime_performance/controls/prepared_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-weightcache-training-g3-v1/prepared_head.py`; SHA256 `67d5edf0012fe4dfeb29a97da85273a22a0344f469dc3e132812a87e5ff89606`.
- `tools/runtime_performance/controls/strict_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-weightcache-training-g3-v1/strict_head.py`; SHA256 `d8d2a7275ff93cbf57f3fb1016a366218016def8470b133846a343960aa87c4c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/aux-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/core-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-weightcache-native-v1/dac_compact_native.hpp`; SHA256 `6fbed4c0b5ba621ce15d688f80bca87a1b6a56008b43ae645c9bf9003332b3aa`.


