# Benchmarks

| Workload | Timing scope | Entry point |
|---|---|---|
| Pulse-update RNG | CUDA tile update | [pulse_update_rng/](pulse_update_rng/) |
| Tiny tile execution | stable full update, whole run, and save/restore | [tile_execution/](tile_execution/) |
| Initial AbsMax + DAC | standalone CUDA component | [initial_absmax_dac/](initial_absmax_dac/) |

The first two use a selected AIHWKit CUDA build. Record its Git revision, the loaded native extension path, and the hardware. On the original workstation, use the `aihwkit-cuda-dev` Conda environment and source the AIHWKit checkout's `load_env.sh` before importing it. See the workload instructions for external dependencies.

Write new outputs to an experiment directory under [report/runs](../report/runs/) or to ignored `outputs/` while collecting results. [Historical evidence](../report/history/) is kept separately.
