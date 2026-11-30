"""Compare the original Tiny workload with and without physical partitioning."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
import time

import torch

from audit_tiny_capacity import check_data, check_end, check_start, load, tile_states
from measure_tiny import idle_status, measure


ARMS = ("unpartitioned", "batched")
BATCH_SIZE = 40
STEPS = 14


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    for option in ("dataset", "trainer", "registration-patch", "unpartitioned-snapshot",
                   "partitioned-snapshot", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.trainer.resolve(strict=True)))
    torch.set_num_threads(2)
    study = Path(__file__).resolve().parent / "study"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshots = dict(unpartitioned=args.unpartitioned_snapshot.resolve(strict=True),
                     batched=args.partitioned_snapshot.resolve(strict=True))
    initial = {arm: tile_states(load(snapshot)) for arm, snapshot in snapshots.items()}
    assert check_start(initial["batched"], initial["unpartitioned"], 128) == 417
    gpu, _ = idle_status(args.gpu)
    pairs = []
    for repeat in range(1, args.repeats + 1):
        order = ARMS if repeat % 2 else ARMS[::-1]
        trial = output / f"repeat-{repeat}"
        results, audits, data = {}, {}, {}
        for arm in order:
            if idle_status(gpu)[1]:
                raise RuntimeError(f"GPU {gpu} is occupied before {arm}")
            print(f"Repeat {repeat}, {arm}", flush=True)
            results[arm] = measure(study, args, arm, trial / arm, gpu, snapshots[arm])
            audits[arm], data[arm] = check_end(
                trial / arm, initial[arm], BATCH_SIZE, STEPS,
            )
            assert audits[arm]["changed"] == audits[arm]["tiles"]
            time.sleep(3)
        assert results["unpartitioned"]["native_path"] == results["batched"]["native_path"]
        check_data(data["unpartitioned"], data["batched"])
        centers = {arm: median(results[arm]["stable_step_ms"]) for arm in ARMS}
        record = dict(arms=results, audits=audits, matched_data=True, median_step_ms=centers,
                      batched_over_unpartitioned=centers["batched"] / centers["unpartitioned"])
        (trial / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        pairs.append(record)
    medians = {arm: median(value for pair in pairs for value in pair["arms"][arm]["stable_step_ms"])
               for arm in ARMS}
    summary = dict(gpu_uuid=gpu, median_step_ms=medians, pairs=pairs)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
