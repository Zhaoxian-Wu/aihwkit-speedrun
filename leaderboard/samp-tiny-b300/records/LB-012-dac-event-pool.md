# LB-012 — Pool DAC buffers with CUDA events

Reuse prepared-DAC storage with event-based lifetime tracking and charge final pool cleanup to the measured operation.

Original stage: DAC event 缓冲池. Job: 160979. Completed: 2026-11-16T12:16:40-05:00.
Complete update: 1.791356581635 s; throughput: 274384.23206131 tokens/s.
Implementation commit: 8b9544788d5d78c000b9807085c13f667281d991.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/DAC_EVENT_TRAINING_DECISION.json`; SHA256 `2f3d74e2a94faafc30b24ba0296d8c9e7961d478bfe5af2eff14866d6e564893`.
Exact original timing field: `candidate_seconds_including_amortized_final_flush`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-dac-event-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/dac_event_pool_cuda.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/dac_event_pool_cuda.cpp`; SHA256 `a3c2be0d867d54df020fc79e308f7810a8a0c17765a95508076ee63f2bed5b72`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_event_native.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/prepared_dac_event_native.cpp`; SHA256 `1c17a163a53672aff9a68029e21e7d5c710ca35d69810172568e73b7e562e194`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_interval.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/prepared_dac_interval.cu`; SHA256 `31d87d6fdff2078ef7024f918cd5f6338a357d27861f4439bd97740dde98c7da`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_native_math.cuh` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/prepared_dac_native_math.cuh`; SHA256 `2722571ce4727c30adc615d5368776474f534d6bbbb0fe4926adf42aebbba681`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_workspace.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/prepared_dac_workspace.cu`; SHA256 `006b6571b2a80fdac45beb43b33d00ae743cb7e5de449eb4c2f2295391a32bf0`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_workspace.inc` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/prepared_dac_workspace.inc`; SHA256 `8f8319d3fbf897ef5507c2c2004da62eddf20ccf44f33c2c855f024b49c29124`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/prepared_dac_interval_native.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/legacy-native-parent/prepared_dac_interval_native.cpp`; SHA256 `59dd83d006e5aa7debd740e1320d0669089fd3b97f606236ced55c2d694523ed`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/qualified-manager-parent.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/legacy-native-parent/qualified-manager-parent.cpp`; SHA256 `9697b47955e5df87472e1ad3dc92217fe45432ff31e25737d06dbd498ae72b83`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/rpu_pulsed_meta_parameter.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/legacy-native-parent/rpu_pulsed_meta_parameter.h`; SHA256 `1e2d28f09155b1dd81615887f19b7e7549118972c40d27b0da9941cfcddaff19`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/legacy-native-parent/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.
- `tools/runtime_performance/controls/dac_event_model_controls.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/dac_event_model_controls.py`; SHA256 `bd21617044a2bfaf09c865c317b349349998bee255aaa050a78308882221f84e`.
- `tools/runtime_performance/controls/prepared_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/prepared_head.py`; SHA256 `67d5edf0012fe4dfeb29a97da85273a22a0344f469dc3e132812a87e5ff89606`.
- `tools/runtime_performance/controls/strict_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/strict_head.py`; SHA256 `d8d2a7275ff93cbf57f3fb1016a366218016def8470b133846a343960aa87c4c`.
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/dac_event_pool.hpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-dac-event-training-g3-v1/event-native-build/dac_event_pool.hpp`; SHA256 `569531ba2388fa79cd89dac2a7170b8183c4d508c0c38f3b371d40b5b8a3d4f0`.


