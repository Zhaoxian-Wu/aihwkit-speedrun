# LB-001 — Reuse unchanged embedding/head row results

Cache physically unchanged rows and reuse their results while retaining the original analog read and invalidation checks.

Original stage: embedding/head 与行结果复用. Job: 117979. Completed: 2026-11-02T20:18:19-05:00.
Complete update: 4.182064666995 s; throughput: 117530.46381112 tokens/s.
Implementation commit: fdac4e281f3b256635af295407f57ed6bbfb02ba.

Original decision: `/home/zw868/Desktop/analog-transformer/report/2026-10-31-llama-sout-performance/G3_ROW_REUSE_TINY_LATE_TRAINING_RESULTS.json`; SHA256 `c42012bb9c702241458e6bffb9e99e869a7da5cbdb07b4e2cc2c7ff02fd93183`.
Exact original timing field: `comparison.candidate-pure.median_seconds`. Evidence kind: `single_gate`.

The displayed-high increase is not an isolated causal attribution. Qualification is reused only for byte-identical historical source; recovering a commit does not qualify a rebuilt library, a new platform, or default native-path integration.

## Recovered implementation sources

Frozen adapter: `adapter-row-reuse-tiny-late-training-g3-v1`.

- `src/rpucuda/cuda/runtime_performance/common/row_reuse.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/row_reuse.cpp`; SHA256 `46a7fa62c516bd27ae37eaec3897d9d5b0b89ae077226697d06b4c2e7a4eebf1`.
- `src/rpucuda/cuda/runtime_performance/common/head_changed_rows.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/head_changed_rows.cu`; SHA256 `24fcabab29b9e4095b5708e3d103777927a9a876e24accee663c727bde51b34b`.
- `src/rpucuda/cuda/runtime_performance/common/head_rows_tiled.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/head_rows_tiled.cu`; SHA256 `dc9063cbcdbcd676e16d762fc466cddc624ae6f01103af6fa7b016da048a160f`.
- `src/rpucuda/cuda/runtime_performance/common/raw_bits_compare.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/raw_bits_compare.cu`; SHA256 `0fcbfa04ebb6f76c834c7c83d8d9871acfc9f7344e424c4fca4256f1d242815f`.
- `src/rpucuda/cuda/runtime_performance/common/fused_embedding.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/fused_embedding.cu`; SHA256 `99999159cbaf108564a3af447c0102e6d6c8ae8e763753f9f4bfd09da9452c83`.
- `src/rpucuda/cuda/runtime_performance/common/exact_energy.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/exact_energy.cu`; SHA256 `1e9b4e0e5367cf1dc70ea065907e9119ac9eea62ea4699026d1d0b288e779660`.
- `src/rpucuda/cuda/runtime_performance/common/output_mapping_control.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/output_mapping_control.cpp`; SHA256 `4760421b636418596c342ff53ab4e609c16a6fb5bb085e86291b918b66efeb1c`.
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_certified_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/bm_flag_certified_io_hook.cpp`; SHA256 `bb5263623ba98b02e968a0636a2477d33d790a582be5db5ecd9077a33c500e8a`.
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_host_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/bm_flag_host_hook.cpp`; SHA256 `e6eb2d76c4889db5bbcc8cb49b74720cf45b1f1c1d3388d36c3951d230e93ab2`.
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_io_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/bm_flag_io_hook.cpp`; SHA256 `683970a61c4303209cff7d2b7da258236f49b99f92f5b459bae73e6bef669e22`.
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_hook.cpp` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/bm_flag_hook.cpp`; SHA256 `2720d06adb6bd23954618fac00c36c7abe3fceafd9c5555847989bb301adf233`.
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/flag_certified.cu`; SHA256 `669871fd4a4b3c3c2a243e36e1dcbb07a8c1afeb871675a351bc3dfffa94543e`.
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/flag_only.cu`; SHA256 `2196061779da74a649b2dea350777bc0029ffc1b10ff7fd6c0e6730e3aaa36b7`.
- `tools/runtime_performance/controls/prepared_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/prepared_head.py`; SHA256 `67d5edf0012fe4dfeb29a97da85273a22a0344f469dc3e132812a87e5ff89606`.
- `tools/runtime_performance/controls/strict_head.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/strict_head.py`; SHA256 `d8d2a7275ff93cbf57f3fb1016a366218016def8470b133846a343960aa87c4c`.
- `tools/runtime_performance/controls/output_mapping.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/output_mapping.py`; SHA256 `67ba3ace1d70a9452032c599dfedcb228614838e67db2c03889d558651716100`.
- `tools/runtime_performance/controls/embedding_preparation.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/embedding_preparation.py`; SHA256 `24dd3cc9c43c6d4ecc36e18bed282e3e8bb20154f9b15fed24176fdd9522cf4c`.
- `tools/runtime_performance/controls/embedding_graph.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/embedding_graph.py`; SHA256 `0b7f568685b8c1d639843197bae877dc3a8b2093e07cda3614f09726b31366cd`.
- `tools/runtime_performance/controls/speculative_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/speculative_embedding.py`; SHA256 `6486bce3abaf23c2c61f9bf1a2c33bb6d5b6b8191bc724bebefd0644deaabe77`.
- `tools/runtime_performance/controls/fused_embedding_manager.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/fused_embedding_manager.py`; SHA256 `b389616ab7dde52b80f41be65e3dbbaa6d1f95ab2377b65b42df8f6279726b65`.
- `tools/runtime_performance/controls/fused_embedding.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/fused_embedding.py`; SHA256 `585abc05c72999e12e7cbda87f67383b697db49b2b94a5d964716560522c6a43`.
- `tools/runtime_performance/controls/bm_flags.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/bm_flags.py`; SHA256 `4c7c7649f816cbe06ede741515369e3cc7eb25328674a1585000a08cc9e6c1eb`.
- `tools/runtime_performance/controls/row_reuse.py` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/adapter-row-reuse-tiny-late-training-g3-v1/row_reuse.py`; SHA256 `685c18d9e578b4be493dba6281ed977745b37a9b41b8b57e4c44478f96613b4a`.
- `src/rpucuda/cuda/runtime_performance/native_v17/io_manager.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-native-sm103-v17/io_manager.cu`; SHA256 `19068607dbd37d75c6525d1dff1ea9164eea54365301e702ff8fd4fd27880b0c`.
- `src/rpucuda/cuda/runtime_performance/native_v17/maximizer.cu` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-native-sm103-v17/maximizer.cu`; SHA256 `18857a0829419714b3bb4e223a62c4ccf9686a4d4615b97b89dbca551250a021`.
- `src/rpucuda/cuda/runtime_performance/native_v17/sout_prepared_head.h` ← `/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-native-sm103-v17/sout_prepared_head.h`; SHA256 `9ca10a4ba35a225ff2ee39103076508ca5230ad2731b763def0b8b7c2853069c`.

The first displayed interval includes the prepared/native-v17 and embedding/head prerequisites. Its large cross-job envelope jump is not an isolated row-reuse ablation. The native-v17 sources are a frozen overlay snapshot, not a replacement of the current core files.
