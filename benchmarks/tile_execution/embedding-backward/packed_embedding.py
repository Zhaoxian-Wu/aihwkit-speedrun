"""Experimental packing for a vocabulary head with one input tile per row."""

from itertools import groupby
from pathlib import Path
import runpy
import sys

import torch


def packed_forward(ctx, ids, embedding, contexts, read_many, groups, addressed=None,
                   max_address_group=None):
    head = embedding.head
    tiles = head.physical_tiles()
    flat = ids.reshape(-1)
    partitions = torch.div(flat, head.size, rounding_mode="floor")
    order = partitions.argsort(stable=True)
    local_ids = flat[order].remainder(head.size)
    counts = torch.bincount(partitions, minlength=len(head.rows)).tolist()

    routes = []
    start = 0
    for tile, count in enumerate(counts):
        stop = start + count
        if count:
            routes.append((tile, order[start:stop], local_ids[start:stop]))
        start = stop

    operands = {}
    bank_start = 0
    for width, matching in groupby(routes, key=lambda route: tiles[route[0]].out_size):
        run = list(matching)
        sizes = [local.numel() for _, _, local in run]
        length = sum(sizes)
        bank_stop = bank_start + length
        bank = flat.new_zeros((length, width), dtype=contexts[0].dtype)
        bank.scatter_(1, local_ids[bank_start:bank_stop, None], 1.0)
        operands.update((tile, onehot) for (tile, _, _), onehot in zip(run, bank.split(sizes)))
        bank_start = bank_stop
    del bank

    parts = {tile: [] for tile, _, _ in routes}
    chunk = embedding.chunk_size
    group_size = head.read_group_size
    if addressed is not None and max_address_group and group_size == 32:
        group_size = max_address_group
    for group in groups(routes, group_size):
        for offset in range(0, max(local.numel() for _, _, local in group), chunk):
            active = [(tile, local) for tile, _, local in group if offset < local.numel()]
            stop = offset + chunk
            options = dict(
                backward=True, row_chunk=getattr(head, "native_row_chunk", 0),
                pack_backward_inputs=head.pack_backward_inputs, batch_adc=head.batch_adc,
                batch_gemm=head.batch_gemm, fuse_gemm_adc=head.fuse_gemm_adc,
            )
            if addressed is not None:
                options["coordinates"] = [local[offset:stop] for _, local in active]
            read = read_many if addressed is None else addressed
            reads = read(
                [tiles[tile] for tile, _ in active],
                [operands[tile][offset:stop] for tile, _ in active], **options,
            )
            for (tile, _), values in zip(active, reads):
                parts[tile].append(values)

    del operands
    ordered = torch.cat([value for tile, _, _ in routes for value in parts[tile]], dim=0)
    del parts
    output = ordered.new_empty(ordered.shape)
    output.index_copy_(0, order, ordered)
    ctx.routes = routes
    ctx.embedding = embedding
    ctx.packed_order = order
    return output.reshape(*ids.shape, head.in_features)


def packed_backward(ctx, errors):
    tiles = ctx.embedding.head.physical_tiles()
    ordered = errors.reshape(-1, errors.shape[-1]).index_select(0, ctx.packed_order)
    existing = []
    additions = []
    start = 0
    for width, matching in groupby(ctx.routes, key=lambda route: tiles[route[0]].out_size):
        run = list(matching)
        bank = ordered.new_zeros((len(run), width, ordered.shape[-1]))
        for (tile, _, local), gradient in zip(run, bank.unbind()):
            stop = start + local.numel()
            gradient.index_add_(0, local, ordered[start:stop])
            context = tiles[tile].analog_ctx
            if context.grad is None:
                context.grad = gradient
            else:
                existing.append(context.grad)
                additions.append(gradient)
            start = stop
    if existing:
        torch._foreach_add_(existing, additions)
    return None, None, *([None] * len(tiles))


def embedding_class(executor, addressed=None, max_address_group=None):
    class PackedEmbeddingRead(executor._EmbeddingRead):
        @staticmethod
        def forward(ctx, ids, embedding, *contexts):
            if not embedding.share_route_inputs:
                return executor._EmbeddingRead.forward(ctx, ids, embedding, *contexts)
            head = embedding.head
            if len(head.cols) != 1 or head.size != 128 or ids.numel() > 40960:
                return executor._EmbeddingRead.forward(ctx, ids, embedding, *contexts)
            return packed_forward(
                ctx, ids, embedding, contexts, executor.read_many, executor._groups, addressed,
                max_address_group,
            )

        @staticmethod
        def backward(ctx, errors):
            if not hasattr(ctx, "packed_order"):
                return executor._EmbeddingRead.backward(ctx, errors)
            return packed_backward(ctx, errors)

    class PackedTiledEmbedding(executor.BatchedTiledEmbedding):
        def forward(self, ids):
            head = self.head
            if not (isinstance(head, executor.BatchedTiledLinear) and ids.is_cuda and ids.numel()):
                return super().forward(ids)
            tiles = head.physical_tiles()
            if not executor._native_tiles(tiles, True):
                return super().forward(ids)
            contexts = (tile.analog_ctx for tile in tiles)
            return PackedEmbeddingRead.apply(ids, self, *contexts)

    return PackedTiledEmbedding


if __name__ == "__main__":
    import executor

    executor.BatchedTiledEmbedding = embedding_class(executor)
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")
