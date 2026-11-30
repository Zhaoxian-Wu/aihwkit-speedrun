"""Apply native addressed products to the packed Tiny embedding reads."""

from functools import partial
from pathlib import Path
import runpy
import sys

import torch

from aihwkit.simulator.tiles import AnalogTile


def read_coordinates(executor, tiles, operands, *, coordinates, **options):
    row_chunk = options["row_chunk"]
    count = len(tiles)

    def fallback():
        outputs = []
        for start in range(0, count, 32):
            outputs.extend(executor.read_many(
                tiles[start:start + 32], operands[start:start + 32], **options,
            ))
        return outputs

    if (
        count <= 1 or not options["batch_adc"]
        or options["batch_gemm"] or options["fuse_gemm_adc"]
        or (row_chunk and any(x.shape[0] > row_chunk for x in operands))
        or not all(type(tile) is AnalogTile and tile.input_range is None for tile in tiles)
        or any(x.dtype != torch.float32 for x in operands)
    ):
        return fallback()
    mapping = []
    if options["pack_backward_inputs"]:
        for start in range(0, count, 32):
            stop = start + 32
            mapping.extend(executor._backward_mapping(tiles[start:stop], operands[start:stop]))
    if len(mapping) != count and any(tile.mapping_scales is not None for tile in tiles):
        return fallback()
    return tiles[0].tile.read_many(
        [tile.tile for tile in tiles], operands, backward=True, is_test=not tiles[0].training,
        backward_mapping=mapping, batch_adc=True, wide_io=True, one_hot_ids=coordinates,
    )


def embedding_class(executor, packed, max_group=None):
    return packed.embedding_class(executor, partial(read_coordinates, executor), max_group)


if __name__ == "__main__":
    import executor

    root = Path(__file__).resolve().parents[1]
    packed = runpy.run_path(str(root / "embedding-backward" / "packed_embedding.py"))
    executor.BatchedTiledEmbedding = packed["embedding_class"](
        executor, partial(read_coordinates, executor),
    )
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")
