# LB-015 — Compact DAC work in original order

Process a compact ordered subset with the original DAC arithmetic and overflow/fallback behavior, including cleanup cost.

Original stage: DAC 有序稀疏压缩. Job: 163694. Completed: 2026-11-17T03:31:06-05:00.
Complete update: 1.726085933860 s; throughput: 284759.86644580 tokens/s.
Implementation commit: 5c1d38e29493bfe0f2fc2783ea2c364f46dbe785.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/DAC_COMPACT_TRAINING_DECISION.json`; SHA256 `1929d5bc06079ce639621d90be418d34ab0bd47ff7908bfb8a6de129fbaed579`.
Exact original timing field: `median_seconds_including_compact_and_DAC_cleanup`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-dac-compact-training-g3-v4`.

- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/aux-build/dac_compact_aux.cu`; SHA256 `b09ad55f6d9dbafa715715f71c2dfe7487c8be45f0cca98ba30023ec0c343033`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/aux-build/dac_compact_aux.inc`; SHA256 `10d0f1572940def08888d43cd37135eb93ba23c65e40f82b2900d1219a10cf51`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/aux-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/dac_compact.cu`; SHA256 `e289fdfbd28a1f2be185cf0c674a1ce4f01cae8d84106c833bbca5ad64ead979`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/dac_compact.inc`; SHA256 `f24253ed2d6227b7324ba482304d3f8aa8ca19c4681881df04a0f8497dd02f38`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_math.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/dac_compact_math.inc`; SHA256 `f1dddf55c86427ed41058f39674fa46b14084a0ddc6e99b8d93b8ed63e86c21b`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_interval.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/prepared_dac_interval.cu`; SHA256 `31d87d6fdff2078ef7024f918cd5f6338a357d27861f4439bd97740dde98c7da`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_native_math.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/prepared_dac_native_math.cuh`; SHA256 `2722571ce4727c30adc615d5368776474f534d6bbbb0fe4926adf42aebbba681`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/prepared_dac_workspace.cu`; SHA256 `006b6571b2a80fdac45beb43b33d00ae743cb7e5de449eb4c2f2295391a32bf0`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/prepared_dac_workspace.inc`; SHA256 `8f8319d3fbf897ef5507c2c2004da62eddf20ccf44f33c2c855f024b49c29124`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/counter-build/dac_density_observer.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/counter-build/dac_density_observer.cu`; SHA256 `d51d73f95c9f3c45127f3ede03c43809d4e17410c4142bf17f2044c77ead6612`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/dac_compact_native.cpp`; SHA256 `9900232fe12e9fab617702954e91df4b6afdd3ce720b116e404daca8caae3fca`.
- `tools/runtime_performance/controls/dac_compact_model_controls.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-compact-training-g3-v4/dac_compact_model_controls.py`; SHA256 `4c14e780485bd259a1ffb690cbe4c67c9f0746aa6b8476c541bb08b288e676af`.
- `tools/runtime_performance/controls/dac_compact_native.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-compact-training-g3-v4/dac_compact_native.py`; SHA256 `f2064c3f6d3b0a72ac916e4adb88dcc087ef46616f0e57193bb7c325f53f37dd`.
- `tools/runtime_performance/controls/prepared_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-compact-training-g3-v4/prepared_head.py`; SHA256 `67d5edf0012fe4dfeb29a97da85273a22a0344f469dc3e132812a87e5ff89606`.
- `tools/runtime_performance/controls/strict_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-compact-training-g3-v4/strict_head.py`; SHA256 `d8d2a7275ff93cbf57f3fb1016a366218016def8470b133846a343960aa87c4c`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/aux-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_validation.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/core-build/dac_compact_validation.hpp`; SHA256 `dc37bb59520a741cf006bbeb10c9727bae5b8b44b728b8b207f73bf976482c89`.
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-dac-compact-native-v3/dac_compact_native.hpp`; SHA256 `6fbed4c0b5ba621ce15d688f80bca87a1b6a56008b43ae645c9bf9003332b3aa`.


