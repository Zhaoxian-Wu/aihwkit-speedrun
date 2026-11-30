"""Queue independent CUDA SAMP writes on the current PyTorch stream."""

from collections.abc import Sequence
from functools import wraps

import torch
from torch import Tensor

from aihwkit.simulator.tiles import AnalogTile


def prepare_write_inputs(
    tiles: Sequence[AnalogTile], increments: Tensor, mapping: Tensor, eyes: dict[tuple, Tensor],
) -> tuple[Tensor, Tensor] | None:
    """Apply the usual mapping to a batch of nominal write commands."""
    first = tiles[0]
    lr_scale = first.mapping_lr_scale
    if any(
        type(tile) is not AnalogTile
        or tile.analog_bias or tile.in_trans or tile.out_trans or tile.input_range is not None
        or tile.mapping_lr_scale != lr_scale
        or getattr(tile.pre_update, "__func__", None) is not AnalogTile.pre_update
        or getattr(tile.update, "__func__", None) is not AnalogTile.update
        for tile in tiles
    ):
        return None

    count, outputs, inputs = increments.shape
    denominator = mapping.squeeze(-1).unsqueeze(1) * lr_scale
    physical = increments.new_empty((count, inputs, outputs))
    torch.div(increments.neg().transpose(1, 2), denominator, out=physical)

    key = (increments.device, increments.dtype, inputs)
    if key not in eyes:
        eyes[key] = torch.eye(inputs, device=increments.device, dtype=increments.dtype)
    return eyes[key], physical


def submit_write_input(tile: AnalogTile, eye: Tensor, physical: Tensor) -> None:
    """Submit an already mapped command to the original CUDA pulse update."""
    tile.set_learning_rate(1.0)
    tile.tile.update(eye, physical, False, False, False, True)


def submit_write_inputs(
    tiles: Sequence[AnalogTile], eye: Tensor, physical: Tensor, completed: list[int],
) -> None:
    """Queue a packed group and expose the successful prefix on exceptions."""
    handles = [tile.tile for tile in tiles]
    update_many = getattr(handles[0], "update_many", None)
    if update_many is not None and all(
        type(handle) is type(handles[0])
        and getattr(tile.set_learning_rate, "__func__", None) is AnalogTile.set_learning_rate
        for tile, handle in zip(tiles, handles)
    ):
        update_many(handles, eye, physical, tiles[0].mapping_lr_scale, completed)
        return
    for tile, rows in zip(tiles, physical.unbind()):
        submit_write_input(tile, eye, rows)
        completed[0] += 1


def enqueue_writes(transfer, *, pack_inputs: bool = False):
    """Reuse the optimizer's physical transfer, with its existing stream ordering."""
    @wraps(transfer)
    def submit(tile, increment):
        if not isinstance(tile, AnalogTile) or not tile.is_cuda:
            return transfer(tile, increment)
        previous = tile.non_blocking
        tile.non_blocking = True
        try:
            return transfer(tile, increment)
        finally:
            tile.non_blocking = previous

    if pack_inputs:
        eyes: dict[tuple, Tensor] = {}

        def prepare(tiles, increments, mapping):
            return prepare_write_inputs(tiles, increments, mapping, eyes)

        submit.prepare_inputs = prepare

    return submit
