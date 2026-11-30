"""Core benchmark: time a single `tile.update()` configuration on GPU.

Usage (library):
    from benchmarks.pulse_update_rng.bench import run_one, BenchConfig
    result = run_one(BenchConfig(d_size=512, x_size=512, batch=64,
                                 device_name="ConstantStep", lr=0.01))

Timing uses torch.cuda.Event for GPU-synchronous measurement. Each call
runs `warmup` iterations (discarded) + `trials × iters_per_trial`
iterations. The reported number is the mean of per-trial means.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from aihwkit.simulator import rpu_base
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import (
    ConstantStepDevice,
    ExpStepDevice,
    LinearStepDevice,
    PowStepDevice,
    SoftBoundsDevice,
)
from aihwkit.simulator.parameters.enums import PulseType
from aihwkit.simulator.presets.devices import (
    EcRamPresetDevice,
    PCMPresetDevice,
    ReRamESPresetDevice,
    ReRamSBPresetDevice,
)
from aihwkit.simulator.rpu_base import cuda
from aihwkit.simulator.tiles.analog import AnalogTile

DEVICE_REGISTRY: dict[str, type] = {
    "ConstantStep": ConstantStepDevice,
    "LinearStep": LinearStepDevice,
    "SoftBounds": SoftBoundsDevice,
    "ExpStep": ExpStepDevice,
    "PowStep": PowStepDevice,
    "ReRamES": ReRamESPresetDevice,
    "ReRamSB": ReRamSBPresetDevice,
    "EcRam": EcRamPresetDevice,
    "PCM": PCMPresetDevice,
}


@dataclass
class BenchConfig:
    d_size: int
    x_size: int
    batch: int
    device_name: str
    lr: float = 0.01
    implicit_pulses: bool = False
    warmup: int = 20
    trials: int = 5
    iters_per_trial: int = 100
    seed: int = 0


@dataclass
class BenchResult:
    config: dict[str, Any]
    ms_per_update_mean: float
    ms_per_update_std: float
    ms_per_update_min: float
    trial_means_ms: list[float]
    dw_mean_abs: float
    dw_std_abs: float
    env: dict[str, str] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        row = dict(self.config)
        row["ms_mean"] = self.ms_per_update_mean
        row["ms_std"] = self.ms_per_update_std
        row["ms_min"] = self.ms_per_update_min
        row["dw_mean_abs"] = self.dw_mean_abs
        row["dw_std_abs"] = self.dw_std_abs
        for k, v in self.env.items():
            row[f"env_{k}"] = v
        return row


def _make_rpu_config(device_name: str, implicit_pulses: bool) -> SingleRPUConfig:
    if device_name not in DEVICE_REGISTRY:
        raise ValueError(
            f"unknown device_name={device_name!r}; choices: {sorted(DEVICE_REGISTRY)}"
        )
    rpu = SingleRPUConfig(device=DEVICE_REGISTRY[device_name]())
    if implicit_pulses:
        rpu.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    return rpu


def _collect_env() -> dict[str, str]:
    env: dict[str, str] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
    }
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)
    env["aihwkit_native_path"] = str(Path(rpu_base.__file__).resolve())
    benchmark_root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=benchmark_root, stderr=subprocess.DEVNULL
        )
        env["benchmark_git_sha"] = sha.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        env["benchmark_git_sha"] = "unknown"
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=benchmark_root, stderr=subprocess.DEVNULL
        )
        env["benchmark_git_branch"] = branch.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        env["benchmark_git_branch"] = "unknown"
    return env


def run_one(cfg: BenchConfig) -> BenchResult:
    if not cuda.is_compiled():
        raise RuntimeError("aihwkit was not compiled with CUDA support")

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)

    rpu = _make_rpu_config(cfg.device_name, cfg.implicit_pulses)
    tile = AnalogTile(cfg.d_size, cfg.x_size, rpu, bias=False).cuda()
    tile.set_learning_rate(cfg.lr)

    x = torch.randn(cfg.batch, cfg.x_size, device="cuda")
    d = torch.randn(cfg.batch, cfg.d_size, device="cuda")

    w_before = tile.get_weights()[0].clone()

    for _ in range(cfg.warmup):
        tile.update(x, d)
    torch.cuda.synchronize()

    trial_means: list[float] = []
    for _ in range(cfg.trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(cfg.iters_per_trial):
            tile.update(x, d)
        end.record()
        torch.cuda.synchronize()
        trial_means.append(start.elapsed_time(end) / cfg.iters_per_trial)

    w_after = tile.get_weights()[0]
    dw = (w_after - w_before).abs()

    return BenchResult(
        config=asdict(cfg),
        ms_per_update_mean=statistics.fmean(trial_means),
        ms_per_update_std=statistics.pstdev(trial_means) if len(trial_means) > 1 else 0.0,
        ms_per_update_min=min(trial_means),
        trial_means_ms=trial_means,
        dw_mean_abs=float(dw.mean().item()),
        dw_std_abs=float(dw.std().item()),
        env=_collect_env(),
    )


def pretty_print(result: BenchResult) -> None:
    c = result.config
    print(
        f"[{c['device_name']:>12s}] "
        f"d={c['d_size']:<5d} x={c['x_size']:<5d} batch={c['batch']:<4d} "
        f"lr={c['lr']:<6.4f} implicit={int(c['implicit_pulses'])} | "
        f"{result.ms_per_update_mean:7.3f} ± {result.ms_per_update_std:6.3f} ms "
        f"(min {result.ms_per_update_min:6.3f}) | "
        f"|Δw|={result.dw_mean_abs:.3e}"
    )


if __name__ == "__main__":
    cfg = BenchConfig(d_size=512, x_size=512, batch=64, device_name="ConstantStep")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include raw trial means and provenance")
    options = parser.parse_args()
    result = run_one(cfg)
    if options.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        pretty_print(result)
