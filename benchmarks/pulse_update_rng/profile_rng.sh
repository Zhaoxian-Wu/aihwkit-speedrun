#!/usr/bin/env bash
# Kernel-level profiling wrapper for the pulse-update RNG benchmark.
#
# Captures Nsight Systems traces for a single configuration, then prints
# a kernel time breakdown. Use this to see *which* kernels — curandSetup,
# kernelUpdateGetCounts_*, kernelUpdateW* — dominate, and how that
# changes after the RNG refactor.
#
# Usage:
#   ./profile_rng.sh baseline  "ConstantStep" 512 64
#   ./profile_rng.sh unified    "ConstantStep" 512 64

set -euo pipefail
cd "$(dirname "$0")/../.."

TAG="${1:-baseline}"
DEVICE="${2:-ConstantStep}"
SIZE="${3:-512}"
BATCH="${4:-64}"

OUT_DIR="benchmarks/pulse_update_rng/results/nsys"
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/${TAG}_${DEVICE}_${SIZE}x${SIZE}_b${BATCH}"

command -v nsys >/dev/null 2>&1 || {
    echo "nsys not found — install Nsight Systems and retry" >&2
    exit 1
}

PY_SNIPPET=$(cat <<PY
from benchmarks.pulse_update_rng.bench import run_one, BenchConfig
cfg = BenchConfig(d_size=${SIZE}, x_size=${SIZE}, batch=${BATCH},
                  device_name="${DEVICE}",
                  warmup=10, trials=1, iters_per_trial=200)
r = run_one(cfg)
print(f"[profile] {cfg} -> {r.ms_per_update_mean:.3f} ms/update")
PY
)

nsys profile \
    --force-overwrite=true \
    --output="$OUT" \
    --trace=cuda,nvtx \
    --sample=none \
    python -c "$PY_SNIPPET"

echo
echo "=== kernel summary ($OUT.nsys-rep) ==="
nsys stats --report cuda_gpu_kern_sum --format table "$OUT.nsys-rep" \
    | head -60
