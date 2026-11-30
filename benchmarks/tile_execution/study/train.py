"""Select an executor for a process-local run of the frozen SAMP trainer."""

import argparse
from contextlib import nullcontext
from functools import wraps
from importlib import import_module
import os
from pathlib import Path
import runpy
import sys

import torch

import samp_tiled
from MixedPrecisionOptim.MpOptimizerMixin import MpOptimizerMixin
from scaled_analog_linear import LogicalAnalogLinear
from executor import BatchedTiledEmbedding, BatchedTiledLinear, per_vector_config
from direct_init import DirectInitialization
from writes import enqueue_writes
from optimizer import BatchedMpAdamW
from snapshots import restore_initial_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor", choices=("unpartitioned", "serial", "batched"), required=True)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--enqueue-writes", action="store_true")
    parser.add_argument("--batch-optimizer", action="store_true")
    parser.add_argument("--batch-adc", action="store_true")
    parser.add_argument("--batch-gemm", action="store_true")
    parser.add_argument("--fuse-gemm-adc", action="store_true")
    parser.add_argument("--initial-snapshot", type=Path)
    parser.add_argument(
        "--tile-initialization", choices=("direct", "parent-slice"), default="direct",
    )
    parser.add_argument("--synchronize-step", action="store_true",
                        help="Synchronize all CUDA work before the frozen trainer logs step times")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.group_size <= 0:
        parser.error("--group-size must be positive")

    trainer = Path(samp_tiled.__file__).with_name("A01-train-analog.py")
    frozen_partition = samp_tiled.partition
    frozen_audit = samp_tiled.audit
    full_width = 2**30
    snapshot = options.initial_snapshot.resolve() if options.initial_snapshot else None
    direct = None
    if options.tile_initialization == "direct" and options.executor != "unpartitioned":
        direct = DirectInitialization(batched=options.executor == "batched")

    @wraps(frozen_partition)
    def partition(model, size, config_factory, seed, *args, **kwargs):
        configured = per_vector_config(config_factory)
        initialized = direct is not None and direct.constructed
        if not initialized and options.executor != "unpartitioned" and size not in (256, 1024):
            model = frozen_partition(model, size, configured, seed, *args, **kwargs)
        elif not initialized:
            partition_size = full_width if options.executor == "unpartitioned" else size
            for name, module in list(model.named_modules()):
                if isinstance(module, LogicalAnalogLinear):
                    parent, _, leaf = name.rpartition(".")
                    owner = model.get_submodule(parent) if parent else model
                    setattr(owner, leaf, samp_tiled.TiledLinear(
                        module, partition_size, configured, seed, *args, **kwargs
                    ))
        if snapshot is not None:
            restore_initial_model(model, snapshot)
            print(f"Initial model snapshot path: {snapshot}", flush=True)
        return model

    @wraps(frozen_audit)
    def audit(model, size):
        return frozen_audit(model, full_width if options.executor == "unpartitioned" else size)

    samp_tiled.audit = audit
    samp_tiled.partition = partition
    if options.executor == "batched":
        BatchedTiledLinear.read_group_size = options.group_size
        BatchedTiledLinear.batch_adc = options.batch_adc
        BatchedTiledLinear.batch_gemm = options.batch_gemm
        BatchedTiledLinear.fuse_gemm_adc = options.fuse_gemm_adc
        samp_tiled.TiledLinear = BatchedTiledLinear
        samp_tiled.TiledEmbedding = BatchedTiledEmbedding

    if options.batch_optimizer:
        import_module("MixedPrecisionOptim.AdamW").MpAdamW = BatchedMpAdamW

    if options.enqueue_writes:
        MpOptimizerMixin._update_mapping_tile = staticmethod(
            enqueue_writes(
                MpOptimizerMixin._update_mapping_tile, pack_inputs=options.batch_optimizer
            )
        )

    if options.synchronize_step:
        original_step = MpOptimizerMixin.step

        @wraps(original_step)
        def synchronized_step(optimizer, *args, **kwargs):
            result = original_step(optimizer, *args, **kwargs)
            torch.cuda.synchronize()
            return result

        MpOptimizerMixin.step = synchronized_step

    args = options.args[1:] if options.args[:1] == ["--"] else options.args
    print(f"SAMP executor={options.executor}, per-vector BM enabled in both directions", flush=True)
    os.chdir(trainer.parent)
    sys.argv = [str(trainer), *args]
    with direct.install() if direct is not None else nullcontext():
        runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
