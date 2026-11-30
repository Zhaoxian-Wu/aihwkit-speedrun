# Small-batch pulse update K prefix sum

The reference source is AIHWKit `auto-evolve` at `db991b16330d8c817dde9a20ff223de91b13eed5`. The [fixed protocol](../../../protocols/pulse-update-constantstep-512-v1.json) exercises batch 64 with explicit stochastic pulses. Both update management and update bit-line management are enabled by default.

## Candidate

`BitLineMaker::makeCounts` calls `computeKandScaleValues` and then `computeKc`. In the reference, `kernelUMGetScaleAndKValues` writes the per-sample pulse lengths and scaling factors. A separate CUB device scan reads the lengths and produces the cumulative offsets and total pulse length.

Profile the normal `tile.update` call after warmup and check the contribution of the scaling kernel and scan on the update stream. If the scan is a plausible contributor to the protocol's 1% target, try an FP32 path for batch sizes through 128 with bit-line management enabled. Use one block to compute the original scale and K, then scan K with CUB BlockScan using the existing aggregate type. Preserve the original arithmetic and the K, scale, and prefix arrays, including the leading zero. Keep the reference path available for other configurations and for callers that use the two operations separately. Pulse generation and RNG-state operations continue through their existing code paths.

## Validation plan

- Compare scale values bitwise, every K entry, every prefix entry and the total. Cover batches 1, 32, 64, 128 and 129, zero inputs, clipping at the K limit, and both layouts.
- Exercise the existing `update_management_helper_test` and `bit_line_maker_test` CUDA cases. With a fixed update-kernel choice and identical starting CUDA RNG state, compare packed pulses, resulting weights and the next draws. Check which kernel the normal benchmark selects in both arms.
- Build the reference and candidate in isolation from the same source base. In a fresh process for each arm, activate `aihwkit-cuda-dev`, source the primary checkout's `load_env.sh`, set `PYTHONPATH` to the corresponding isolated Python package and research root, and run `python3 -m benchmarks.pulse_update_rng.bench --json`. Confirm each arm's loaded extension from the JSON.
- Use three pairs with alternating arm order and the same idle device, runtime and clock settings. Retain all five trial means per arm plus setup observations. Stop before implementing if the profile shows too little scan time to justify the hypothesis. Stop qualification on a semantic mismatch or a paired median gain below 1%.

## Local preflight

On November 29, 2026, two RTX PRO 6000 Blackwell cards were at 86% to 90% utilization across the successful host queries. The sandboxed query could not communicate with the NVIDIA driver. There was no idle device for the reference profile or matched timing. No GPU workload ran and no timing samples were collected.

Release CMake configuration succeeded from the clean `auto-evolve` worktree in `aihwkit-cuda-dev`, using CUDA 12.9.86, MKL and the SM120 target. Compilation of the reference `update_management_helper.cu` and `bit_line_maker.cu` objects succeeded. The generated files are in `/tmp/aihwkit-speedrun-pulse-k-reference-preflight`. The preflight ended at object compilation.

The preflight used these commands after sourcing the primary checkout's `load_env.sh` from the auto-evolve worktree.

```bash
cmake -S . -B /tmp/aihwkit-speedrun-pulse-k-reference-preflight \
  -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DRPU_BLAS=MKL \
  -DRPU_CUDA_ARCHITECTURES=120 -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build /tmp/aihwkit-speedrun-pulse-k-reference-preflight --parallel 2 \
  --target src/rpucuda/cuda/update_management_helper.o src/rpucuda/cuda/bit_line_maker.o
```
