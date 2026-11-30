"""Measure one Tiny arm with the active AIHWKit installation."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


STABLE_STEPS = (5, 6, 7, 9, 10, 11, 12)


def idle_status(gpu: str) -> tuple[str, list[str]]:
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=uuid", "--format=csv,noheader"], text=True,
    ).strip()
    processes = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_uuid}", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True,
    ).split()
    return gpu_uuid, processes


def read_measurements(output: Path, stable_steps=STABLE_STEPS) -> dict[str, Any]:
    log = (output / "train.log").read_text()
    samples = {int(step): float(ms) for step, ms in re.findall(
        r"\biter (\d+): loss [\d.]+, time ([\d.]+)ms", log
    )}
    profile, = (output / "memory").glob("*-rank0-memory.jsonl")
    snapshots = {
        row["label"]: row for row in map(json.loads, profile.read_text().splitlines())
    }
    # These windows exclude the frozen trainer's validation and saves.
    stable_memory = [snapshots[f"train_step_{step}_after_optimizer"] for step in stable_steps]
    native = re.search(r"^CUDA native path: (.+)$", log, re.MULTILINE)
    model = re.search(r"^Initial model snapshot path: (.+)$", log, re.MULTILINE)
    if native is None or model is None:
        raise RuntimeError(f"Native or initial model path missing from {output / 'train.log'}")
    return {
        "native_path": native[1],
        "initial_model_path": model[1],
        "stable_step_ms": [samples[step] for step in stable_steps],
        "stable_indices": stable_steps,
        "all_step_ms": samples,
        "stable_peak_allocated_bytes": max(row["max_allocated_bytes"] for row in stable_memory),
        "stable_peak_reserved_bytes": max(row["max_reserved_bytes"] for row in stable_memory),
    }


def measure(study, args, arm, output, gpu_uuid, initial_snapshot):
    output.mkdir(parents=True)
    root = study.parent
    launcher = [sys.executable, str(study / "run.py"), "--trainer", str(args.trainer),
                "--registration-patch", str(args.registration_patch)]
    if arm == "batched":
        launcher.extend(str(root / path) for path in (
            "embedding-backward/packed_embedding.py",
            "embedding-backward/streamed_head_backward.py",
            "wide-io/enable_hybrid.py",
        ))
    launcher.extend((
        str(root / "dense_head_capacity.py"), "--without-bm-diagnostics",
        str(root / "chunked_loss.py"),
        str(study / "train.py"),
        "--executor", arm, "--synchronize-step", "--group-size", "32",
        "--initial-snapshot", str(initial_snapshot),
    ))
    if arm == "batched":
        launcher.extend(("--enqueue-writes", "--batch-optimizer", "--batch-adc"))
    trainer = [
        "config/project.py", "--dataset=owt_full", f"--dataset_dir={args.dataset.resolve()}",
        "--model_scale=tiny", "--SAMP_ARRAY_SIZE=128", "--device=cuda:0", "--seed=1337",
        "--batch_size=40", "--gradient_accumulation_steps=12", "--block_size=1024",
        "--learning_rate=0.0006", "--min_lr=0.00006", "--warmup_iters=13", "--lr_decay_iters=278",
        "--max_iters=14", "--scaling_curve_eval_schedule=True", "--scaling_curve_total_iters=278",
        "--eval_batch_size=12", "--eval_microbatch_size=12", "--eval_iters=10",
        "--eval_at_end=True", "--log_interval=1", "--dtype=float32", "--compile=False",
        "--wandb_log=False", "--LOG_IN_FILE=False", "--save_checkpoint=True",
        "--always_save_checkpoint=True", "--checkpoint_interval_steps=50", "--weight_decay=0.0",
        "--S_OUT_HEAD_BACKWARD_RAIL_RULE=constant_3p5_v1",
        "--init_from=scratch", "--experiment_protocol_id=tile-execution-tiny-b40",
        f"--checkpoint_dir={output / 'checkpoints'}", f"--memory_profile_dir={output / 'memory'}",
    ]
    command = [*launcher, "--", *trainer]
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "WANDB_MODE": "offline",
    }
    interference = set()
    start = time.monotonic()
    board_peak_mib = 0
    with (output / "train.log").open("w") as log:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                _, pids = idle_status(gpu_uuid)
                interference.update(pid for pid in pids if pid != str(process.pid))
                if interference:
                    process.terminate()
                    break
                mem = subprocess.check_output(
                    ["nvidia-smi", f"--id={gpu_uuid}", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"], text=True,
                )
                board_peak_mib = max(board_peak_mib, int(mem.strip()))
                time.sleep(1)
    if process.returncode or interference:
        raise RuntimeError(
            f"Invalid {arm} run: exit={process.returncode}, concurrent CUDA={interference}"
        )
    result = {
        **read_measurements(output),
        "peak_board_mib": board_peak_mib,
        "whole_run_seconds": time.monotonic() - start,
    }
    if Path(result["initial_model_path"]) != initial_snapshot:
        raise RuntimeError(f"{arm} did not restore the requested snapshot {initial_snapshot}")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
