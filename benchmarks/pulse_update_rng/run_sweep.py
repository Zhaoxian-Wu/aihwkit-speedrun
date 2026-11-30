"""Run a named sweep and write results to CSV.

Example:
    python -m benchmarks.pulse_update_rng.run_sweep \\
        --sweep rng_focus --tag baseline \\
        --out benchmarks/pulse_update_rng/results/baseline.csv

After the RNG refactor, re-run with `--tag unified_rng` and feed both CSVs
to `compare.py`.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from .bench import BenchResult, pretty_print, run_one
from .configs import SWEEPS


def _write_csv(results: list[BenchResult], out_path: Path, tag: str) -> None:
    rows = []
    for r in results:
        row = r.to_row()
        row["tag"] = tag
        rows.append(row)
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    p.add_argument("--tag", required=True, help="label for this run (e.g. 'baseline', 'unified_rng')")
    p.add_argument("--out", required=True, type=Path, help="output CSV path")
    p.add_argument("--dry-run", action="store_true", help="print configs and exit")
    args = p.parse_args(argv)

    configs = SWEEPS[args.sweep]
    print(f"sweep={args.sweep!r} tag={args.tag!r}  n_configs={len(configs)}")
    if args.dry_run:
        for cfg in configs:
            print(f"  {cfg}")
        return 0

    results: list[BenchResult] = []
    t0 = time.time()
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] ", end="", flush=True)
        try:
            r = run_one(cfg)
            pretty_print(r)
            results.append(r)
        except Exception as exc:  # keep sweep alive on single-config failure
            print(f"ERROR on {cfg}: {exc}", file=sys.stderr)

    _write_csv(results, args.out, args.tag)
    print(f"wrote {len(results)} rows to {args.out}  ({time.time() - t0:.1f} s total)")
    return int(len(results) != len(configs))


if __name__ == "__main__":
    raise SystemExit(main())
