# Pulse update RNG

Measure CUDA `tile.update()` latency and collect weight-change statistics. The sweep covers explicit stochastic pulses and deterministic implicit pulses, devices, tile shapes, and batch sizes. Use an installed CUDA-enabled AIHWKit build on a real GPU.

From the research root on the original workstation, resolve the `aihwkit/` link, activate `aihwkit-cuda-dev`, and source the checkout's environment. Pin the loaded implementation and the experiment checkout separately.

```bash
AIHWKIT_ROOT="$(cd -P aihwkit && pwd)"
conda activate aihwkit-cuda-dev
source "$AIHWKIT_ROOT/load_env.sh"
export PYTHONPATH="$AIHWKIT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
```

From the research repository root, inspect a quick sweep or run the fixed ConstantStep protocol.

```bash
python3 -m benchmarks.pulse_update_rng.run_sweep \
  --sweep quick --tag preflight --out outputs/preflight.csv --dry-run
python3 -m benchmarks.pulse_update_rng.bench --json
```

The JSON command uses 512 × 512, batch 64, explicit pulses, seed 0, 20 warmups, and five trials. It records each trial mean and the path to the loaded AIHWKit native module. The benchmark Git SHA refers to this research repository. Record the AIHWKit revision, GPU driver and machine settings in the run record. [Fixed comparison protocol](../../protocols/pulse-update-constantstep-512-v1.json)

For broad diagnostics, run a named sweep such as `full` on each matched build with unique output paths. A partial sweep retains completed rows and returns nonzero.

```bash
python3 -m benchmarks.pulse_update_rng.run_sweep \
  --sweep full --tag reference --out outputs/reference.csv
python3 -m benchmarks.pulse_update_rng.run_sweep \
  --sweep full --tag candidate --out outputs/candidate.csv
python3 -m benchmarks.pulse_update_rng.compare \
  --before outputs/reference.csv --after outputs/candidate.csv
bash benchmarks/pulse_update_rng/profile_rng.sh reference ConstantStep 512 64
```

The last command requires Nsight Systems. It reports time in RNG setup, pulse counting, and weight update kernels. CSV comparison flags drift in `|Δw|` statistics. A run must still check the experiment's RNG and numerical contract. The original CSVs are in [historical evidence](../../report/history/pulse-update-rng/).
