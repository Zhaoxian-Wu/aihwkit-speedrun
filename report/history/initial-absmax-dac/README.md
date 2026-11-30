# Initial AbsMax + deterministic DAC component

On a CUDA 12.9 / SM103 B300, the fused component reduced median CUDA latency by 9.57%–38.83% over 10 historical Llama train/evaluation shapes. Timing used six alternating-order paired blocks per shape and eight calls per arm per block. The reference wraps original CUB AbsMax and vector4 DAC with explicit resets and a D2D copy. Common buffer allocation is outside the timed boundary. Numeric evidence reports bitwise matches over 64 cases and unchanged Torch RNG. Native I/O integration and complete-update qualification remain open.

- [PERF-001 evidence and per-shape timing](PERF-001.json)
- [Timing re-audit](timing-reaudit.json) and [historical migration validation](validation.json)
- [Original migration metadata](MIGRATION.json)
- [Earlier complete-update Llama/SAMP baselines](LEGACY_SOUT_BASELINE.json)
- [Archived component source and build requirements](../../../benchmarks/initial_absmax_dac/)

The source is from AIHWKit archive commit `096b193d7caba190745756bd1da3ab3370d12516`. The historical binding checks exercised the loaded AIHWKit CUDA core. The original component comparison used separately pinned binaries.
