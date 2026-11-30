"""Named sweep configurations for the pulse-update RNG benchmark.

Each named sweep is a list of `BenchConfig`. Sweeps are designed so the
RNG-refactor signal is visible:

- `rng_focus`: pairs of (stochastic, implicit) configs. Implicit mode
  skips `curand_uniform` in pulse generation — the gap between the two
  approximates current RNG cost.
- `device_sweep`: varies device types; each device's write-noise path
  exercises `curand_normal` differently.
- `size_sweep`: tile size grows, so per-thread `curandState` arrays grow.
- `batch_sweep`: batch size grows, so Stage-A RNG work grows linearly.
- `quick`: ~30 s smoke set for local iteration.
- `full`: ~10 min union of the above, for before/after comparisons.
"""

from __future__ import annotations

from .bench import BenchConfig

_BASE_DEVICE = "ConstantStep"


def _rng_focus() -> list[BenchConfig]:
    out: list[BenchConfig] = []
    for size in (256, 1024):
        for batch in (32, 256):
            for implicit in (False, True):
                out.append(
                    BenchConfig(
                        d_size=size,
                        x_size=size,
                        batch=batch,
                        device_name=_BASE_DEVICE,
                        implicit_pulses=implicit,
                    )
                )
    return out


def _device_sweep() -> list[BenchConfig]:
    devices = ["ConstantStep", "LinearStep", "SoftBounds", "ExpStep", "PCM", "ReRamES"]
    return [
        BenchConfig(d_size=512, x_size=512, batch=64, device_name=dev) for dev in devices
    ]


def _size_sweep() -> list[BenchConfig]:
    return [
        BenchConfig(d_size=s, x_size=s, batch=64, device_name=_BASE_DEVICE)
        for s in (128, 256, 512, 1024, 2048)
    ]


def _batch_sweep() -> list[BenchConfig]:
    return [
        BenchConfig(d_size=512, x_size=512, batch=b, device_name=_BASE_DEVICE)
        for b in (1, 8, 32, 128, 512, 2048)
    ]


def _quick() -> list[BenchConfig]:
    return [
        BenchConfig(d_size=256, x_size=256, batch=32, device_name="ConstantStep",
                    trials=3, iters_per_trial=50),
        BenchConfig(d_size=256, x_size=256, batch=32, device_name="ConstantStep",
                    implicit_pulses=True, trials=3, iters_per_trial=50),
        BenchConfig(d_size=512, x_size=512, batch=128, device_name="SoftBounds",
                    trials=3, iters_per_trial=50),
    ]


def _full() -> list[BenchConfig]:
    seen: set[tuple] = set()
    merged: list[BenchConfig] = []
    for cfgs in (_rng_focus(), _device_sweep(), _size_sweep(), _batch_sweep()):
        for cfg in cfgs:
            key = (cfg.d_size, cfg.x_size, cfg.batch, cfg.device_name,
                   cfg.lr, cfg.implicit_pulses)
            if key in seen:
                continue
            seen.add(key)
            merged.append(cfg)
    return merged


SWEEPS: dict[str, list[BenchConfig]] = {
    "quick": _quick(),
    "rng_focus": _rng_focus(),
    "device_sweep": _device_sweep(),
    "size_sweep": _size_sweep(),
    "batch_sweep": _batch_sweep(),
    "full": _full(),
}
