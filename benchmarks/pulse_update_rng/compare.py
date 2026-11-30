"""Compare two benchmark CSVs (baseline vs. optimized) and report speedups.

Example:
    python -m benchmarks.pulse_update_rng.compare \\
        --before benchmarks/pulse_update_rng/results/baseline.csv \\
        --after  benchmarks/pulse_update_rng/results/unified_rng.csv

Output: per-row speedup + aggregate statistics. The script also runs a
statistical sanity check on |Δw|: if the post-change mean or std deviates
by more than ±50% from baseline the row is flagged, since a correct RNG
refactor should preserve the pulse-update distribution.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

KEY_COLS = ("d_size", "x_size", "batch", "device_name", "lr", "implicit_pulses")


def _load(path: Path) -> dict[tuple, dict[str, Any]]:
    out: dict[tuple, dict[str, Any]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in KEY_COLS)
            out[key] = row
    return out


def _fmt_key(key: tuple) -> str:
    d, x, b, dev, lr, imp = key
    return f"{dev:>12s} d={d:<5s} x={x:<5s} batch={b:<5s} lr={lr:<6s} imp={imp}"


def _dw_flag(before_mean: float, after_mean: float,
             before_std: float, after_std: float) -> str:
    """Flag rows where |Δw| distribution drifted > 50%."""
    def rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-12)

    mean_drift = rel(after_mean, before_mean)
    std_drift = rel(after_std, before_std)
    if mean_drift > 0.5 or std_drift > 0.5:
        return f" !! |Δw| drift mean={mean_drift:.0%} std={std_drift:.0%}"
    return ""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", required=True, type=Path)
    p.add_argument("--after", required=True, type=Path)
    p.add_argument("--sort-by", choices=["speedup", "saving_ms"], default="speedup")
    args = p.parse_args(argv)

    before = _load(args.before)
    after = _load(args.after)

    only_before = set(before) - set(after)
    only_after = set(after) - set(before)
    common = set(before) & set(after)

    if only_before:
        print(f"[warn] {len(only_before)} rows in BEFORE but not AFTER")
    if only_after:
        print(f"[warn] {len(only_after)} rows in AFTER but not BEFORE")

    rows: list[tuple[tuple, float, float, float, float, float, str]] = []
    for key in common:
        b = before[key]
        a = after[key]
        b_ms = float(b["ms_mean"])
        a_ms = float(a["ms_mean"])
        speedup = b_ms / max(a_ms, 1e-9)
        saving_ms = b_ms - a_ms
        flag = _dw_flag(
            float(a["dw_mean_abs"]), float(b["dw_mean_abs"]),
            float(a["dw_std_abs"]), float(b["dw_std_abs"]),
        )
        rows.append((key, b_ms, a_ms, speedup, saving_ms, float(a["ms_std"]), flag))

    if args.sort_by == "speedup":
        rows.sort(key=lambda r: r[3], reverse=True)
    else:
        rows.sort(key=lambda r: r[4], reverse=True)

    tag_b = next(iter(before.values())).get("tag", "before")
    tag_a = next(iter(after.values())).get("tag", "after")
    print(f"\ncomparison: {tag_b} → {tag_a}\n{'-' * 80}")
    for key, b_ms, a_ms, speedup, saving_ms, a_std, flag in rows:
        print(
            f"{_fmt_key(key)} | "
            f"{b_ms:7.3f} → {a_ms:7.3f} ms (±{a_std:.3f}) | "
            f"{speedup:5.2f}× ({saving_ms:+.3f} ms){flag}"
        )

    if rows:
        speedups = [r[3] for r in rows]
        print(f"\n{len(rows)} rows | "
              f"median {sorted(speedups)[len(speedups)//2]:.2f}× | "
              f"min {min(speedups):.2f}× | max {max(speedups):.2f}×")
        flagged = sum(1 for r in rows if r[6])
        if flagged:
            print(f"!! {flagged}/{len(rows)} rows flagged for |Δw| drift — "
                  f"check correctness before trusting speedup numbers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
