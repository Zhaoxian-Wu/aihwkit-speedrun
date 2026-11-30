"""Bounded native read groups and logical-gradient scheduling for frozen SAMP."""

from collections.abc import Iterator, Sequence

import torch
from torch import Tensor
from torch.autograd import Function

from aihwkit.simulator.tiles import AnalogTile

from samp_tiled import TiledEmbedding, TiledLinear
from scaled_analog_linear import (
    BACKWARD_IDENTITY,
    BACKWARD_L2,
    BACKWARD_RMS,
    FORWARD_GELU,
    FORWARD_IDENTITY,
    FORWARD_RMS,
    _exact_nonzero_scale,
    gelu_midpoint_normalize,
    rms_normalize,
)


def per_vector_config(factory):
    """Use the same native retry strategy in the reference and candidate."""
    def configure(name, module, config):
        config = factory(name, module, config)
        config.forward.bm_per_vector = True
        config.backward.bm_per_vector = True
        return config

    return configure


def _native_tiles(tiles, backward):
    return all(
        tile.is_cuda and not (tile.analog_bias or tile.in_trans or tile.out_trans)
        and hasattr(tile.tile, "supports_batched_read")
        and tile.tile.supports_batched_read(backward)
        for tile in tiles
    )


@torch.no_grad()
def read_many(
    tiles: Sequence, operands: Sequence[Tensor], *, backward: bool, row_chunk: int = 0,
    defer_mapping: bool = False, pack_backward_inputs: bool = True,
    batch_adc: bool = False, batch_gemm: bool = False, fuse_gemm_adc: bool = False,
) -> list[Tensor]:
    """Read one group, preserving each tile's original vector chunk boundaries."""
    if len(tiles) != len(operands):
        raise ValueError("Expected one operand per tile")
    if not tiles:
        return []
    is_test = not tiles[0].training
    use_native = _native_tiles(tiles, backward) and all(tile.input_range is None for tile in tiles)
    if not use_native or (not backward and any(tile.training == is_test for tile in tiles)):
        if defer_mapping:
            raise RuntimeError("Deferred mapping requires a native CUDA group")
        if backward:
            return [tile.backward(value, ctx=None) for tile, value in zip(tiles, operands)]
        return [
            tile.joint_forward(value, is_test=not tile.training, ctx=None)
            for tile, value in zip(tiles, operands)
        ]
    flat = [value.reshape(-1, value.shape[-1]) for value in operands]
    mapping = _backward_mapping(tiles, flat) if backward and pack_backward_inputs else []
    if mapping:
        prepared = flat
    else:
        prepared = []
        contiguous = {}
        for tile, value, original in zip(tiles, flat, operands):
            if backward:
                value = tile.pre_backward(value, 1, ctx=None)
            else:
                # Reuse a strided input partition copied for another tile in this group.
                key = id(original)
                if key not in contiguous:
                    contiguous[key] = value.contiguous()
                value = contiguous[key]
            prepared.append(value.contiguous())

    count = max(value.shape[0] for value in prepared)
    parts: list[list[Tensor]] = [[] for _ in tiles]
    chunk = row_chunk or max(count, 1)
    for start in range(0, count, chunk):
        active = [i for i, value in enumerate(prepared) if start < value.shape[0]]
        outputs = tiles[0].tile.read_many(
            [tiles[i].tile for i in active],
            [prepared[i][start:start + chunk] for i in active],
            backward=backward,
            is_test=is_test,
            **({"backward_mapping": [mapping[i] for i in active]} if mapping else {}),
            **({"batch_adc": True} if batch_adc or batch_gemm or fuse_gemm_adc else {}),
            **({"batch_gemm": True} if batch_gemm or fuse_gemm_adc else {}),
            **({"fuse_gemm_adc": True} if fuse_gemm_adc else {}),
        )
        for i, output in zip(active, outputs):
            tile = tiles[i]
            if backward:
                parts[i].append(tile.post_backward(output, 1, ctx=None))
            elif defer_mapping:
                parts[i].append(output)
            else:
                parts[i].append(tile.post_forward(output, 1, is_test, ctx=None))

    result = []
    for tile, part, original in zip(tiles, parts, operands):
        if not part:
            width = tile.in_size if backward else tile.out_size
            result.append(original.new_empty((*original.shape[:-1], width)))
        else:
            output = part[0] if len(part) == 1 else torch.cat(part, dim=0)
            result.append(output.reshape(*original.shape[:-1], output.shape[-1]))
    return result


def _groups(items, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _reducer(tiles, enabled):
    if enabled and len(tiles) <= 32:
        return getattr(tiles[0].tile, "accumulate_read_outputs", None)
    return None


def _backward_mapping(tiles, values):
    if len(tiles) > 32 or not all(
        type(tile) is AnalogTile and value.dtype == torch.float32
        for tile, value in zip(tiles, values)
    ):
        return []
    mapping = [tile.get_mapping_scales() for tile in tiles]
    if all(
        scale is not None and scale.dtype == torch.float32 and scale.is_contiguous()
        and scale.device == value.device and scale.numel() in (1, tile.out_size)
        for tile, value, scale in zip(tiles, values, mapping)
    ):
        return mapping
    return []


def _deferred_forward_mapping(tiles):
    if not all(
        type(tile) is AnalogTile and tile.input_range is None
        and tile.training == tiles[0].training
        and not hasattr(tile.rpu_config.pre_post, "periph_quant")
        for tile in tiles
    ) or not _native_tiles(tiles, False):
        return []
    mapping = [tile.get_mapping_scales() for tile in tiles]
    if all(
        scale is not None and scale.dtype == torch.float32 and scale.is_contiguous()
        and scale.numel() in (1, tile.out_size) for tile, scale in zip(tiles, mapping)
    ):
        return mapping
    return []


def _accumulate(context, gradient: Tensor) -> None:
    if context.grad is None:
        context.grad = gradient.clone(memory_format=torch.contiguous_format)
    else:
        context.grad.add_(gradient)


def _accumulate_weight_gradients(layer, tiles, inputs, errors):
    x = inputs.reshape(-1, inputs.shape[-1])
    d = errors.reshape(-1, errors.shape[-1])
    col_count = len(layer.cols)
    size = layer.size
    rows_per_group = max(1, layer.read_group_size // col_count)
    for rows in _groups(list(range(len(layer.rows))), rows_per_group):
        start = layer.rows[rows[0]]
        end = min(layer.rows[rows[-1]] + size, layer.out_features)
        gradients = d[:, start:end].T @ x
        full_rows = (end - start) // size
        full_cols = layer.in_features // size
        packed = None
        if layer.pack_weight_gradients and full_rows * full_cols > 1:
            # One copy into disjoint contiguous tile views. Only edge tiles
            # need individual copies.
            interior = gradients[:full_rows * size, :full_cols * size]
            packed = (
                interior.view(full_rows, size, full_cols, size)
                .permute(0, 2, 1, 3).contiguous()
            )

        existing, additions = [], []
        for local_row, ri in enumerate(rows):
            r = layer.rows[ri] - start
            for ci, col in enumerate(layer.cols):
                tile = tiles[ri * col_count + ci]
                context = tile.analog_ctx
                if packed is None or local_row >= full_rows or ci >= full_cols:
                    _accumulate(context, gradients[r:r + tile.out_size, col:col + tile.in_size])
                elif context.grad is None:
                    context.grad = packed[local_row, ci]
                else:
                    existing.append(context.grad)
                    additions.append(packed[local_row, ci])
        if existing:
            torch._foreach_add_(existing, additions)


class _LayerRead(Function):
    @staticmethod
    def forward(ctx, inputs, pre_gelu, layer, *contexts):
        tiles = layer.physical_tiles()
        outputs = inputs.new_empty((*inputs.shape[:-1], layer.out_features))
        packed = []
        for col in layer.cols:
            raw = inputs[..., col:col + layer.size]
            if layer.forward_mode == FORWARD_GELU:
                bare, inverse, zero, _, active = gelu_midpoint_normalize(
                    raw, pre_gelu[..., col:col + layer.size], layer.eps, layer.tail_sigma
                )
                flat = bare.reshape(-1, bare.shape[-1])
                operand = torch.cat((flat, flat.new_ones((1, flat.shape[-1]))))
                packed.append((operand, inverse, zero, active))
            elif layer.forward_mode == FORWARD_IDENTITY:
                packed.append((raw.detach().contiguous(), None, None, None))
            else:
                bare, inverse, active = rms_normalize(raw, layer.eps)
                packed.append((bare, inverse, None, active))

        col_count = len(layer.cols)
        for group in _groups(list(range(len(tiles))), layer.read_group_size):
            operands = [packed[i % col_count][0] for i in group]
            group_tiles = [tiles[i] for i in group]
            reducer = _reducer(
                group_tiles,
                layer.fuse_read_outputs and layer.forward_mode in (FORWARD_IDENTITY, FORWARD_RMS),
            )
            mapping = _deferred_forward_mapping(group_tiles) if reducer else []
            partials = read_many(
                group_tiles, operands, backward=False, defer_mapping=bool(mapping),
                row_chunk=getattr(layer, "native_row_chunk", 0), batch_adc=layer.batch_adc,
                batch_gemm=layer.batch_gemm, fuse_gemm_adc=layer.fuse_gemm_adc,
            )
            if mapping:
                reducer(
                    outputs.view(-1, layer.out_features),
                    [p.reshape(-1, p.shape[-1]) for p in partials],
                    [layer.rows[i // col_count] for i in group],
                    [i % col_count == 0 for i in group],
                    mapping,
                    [packed[i % col_count][1] for i in group] if packed[0][1] is not None else [],
                    [packed[i % col_count][3] for i in group] if packed[0][3] is not None else [],
                )
                continue
            for i, partial in zip(group, partials):
                ri, ci = divmod(i, col_count)
                _, inverse, zero, active = packed[ci]
                if zero is not None:
                    partial = (
                        inverse * partial[:-1].reshape(*inputs.shape[:-1], partial.shape[-1])
                        + zero * partial[-1]
                    )
                elif inverse is not None:
                    partial = inverse * partial
                if active is not None:
                    partial = torch.where(active, partial, 0.0)
                row = layer.rows[ri]
                target = outputs[..., row:row + layer.size]
                if ci == 0:
                    target.copy_(partial)
                else:
                    target.add_(partial)
        ctx.layer = layer
        ctx.save_for_backward(inputs)
        return outputs

    @staticmethod
    def backward(ctx, errors):
        layer = ctx.layer
        inputs, = ctx.saved_tensors
        tiles = layer.physical_tiles()
        col_count = len(layer.cols)
        rows = [errors[..., row:row + layer.size] for row in layer.rows]
        normalized = []
        for ri, error in enumerate(rows):
            mode = layer.blocks[ri * col_count].backward_mode
            if mode == BACKWARD_IDENTITY:
                normalized.append((error, None, None))
            else:
                square = error.float().square()
                energy = (square.sum if mode == BACKWARD_L2 else square.mean)(-1, keepdim=True)
                scale, active = _exact_nonzero_scale(energy, error.dtype)
                normalized.append((torch.where(active, error / scale, 0.0), scale, active))

        _accumulate_weight_gradients(layer, tiles, inputs, errors)

        grad_input = torch.empty_like(inputs, memory_format=torch.contiguous_format)
        order = list(reversed(range(len(tiles))))
        for group in _groups(order, layer.read_group_size):
            group_tiles = [tiles[i] for i in group]
            partials = read_many(
                group_tiles, [normalized[i // col_count][0] for i in group],
                backward=True, row_chunk=getattr(layer, "native_row_chunk", 0),
                pack_backward_inputs=layer.pack_backward_inputs, batch_adc=layer.batch_adc,
                batch_gemm=layer.batch_gemm, fuse_gemm_adc=layer.fuse_gemm_adc,
            )
            reducer = _reducer(group_tiles, layer.fuse_read_outputs)
            scales = [normalized[i // col_count][1] for i in group]
            masks = [normalized[i // col_count][2] for i in group]
            compatible_scales = all(scale is None for scale in scales) or all(
                scale is not None and scale.is_contiguous() and mask.is_contiguous()
                for scale, mask in zip(scales, masks)
            )
            if reducer and compatible_scales and all(p.is_contiguous() for p in partials):
                reducer(
                    grad_input.view(-1, layer.in_features),
                    [p.reshape(-1, p.shape[-1]) for p in partials],
                    [layer.cols[i % col_count] for i in group],
                    [i // col_count == len(layer.rows) - 1 for i in group],
                    [],
                    scales if scales[0] is not None else [],
                    masks if masks[0] is not None else [],
                )
                continue
            for i, partial in zip(group, partials):
                ri, ci = divmod(i, col_count)
                _, scale, active = normalized[ri]
                if scale is not None:
                    partial = torch.where(active, scale * partial, 0.0)
                col = layer.cols[ci]
                target = grad_input[..., col:col + layer.size]
                if ri == len(layer.rows) - 1:
                    target.copy_(partial)
                else:
                    target.add_(partial)
        return grad_input, None, None, *([None] * len(tiles))


class BatchedTiledLinear(TiledLinear):
    """Opt-in executor with the original Parameter and tile state layout."""

    read_group_size = 16
    fuse_read_outputs = True
    pack_weight_gradients = True
    pack_backward_inputs = True
    batch_adc = False
    batch_gemm = False
    fuse_gemm_adc = False

    def physical_tiles(self):
        return [block.analog_linear.analog_module for block in self.blocks]

    def _read(self, x, pre_gelu=None):
        tiles = self.physical_tiles()
        if (
            not x.is_cuda or not x.numel() or x.dtype != torch.float32
            or (self.forward_mode == FORWARD_GELU and pre_gelu is None)
            or any(
                b.learned_output_scale or b.exact_forward_row_sum
                or b._diagnostics_enabled
                or b.read_interpolation_enabled or b.read_range_enabled
                or getattr(b, "channel_recompute_mode", "native") != "native"
                or b.backward_mode not in (BACKWARD_IDENTITY, BACKWARD_L2, BACKWARD_RMS)
                for b in self.blocks
            )
            or any(
                t.analog_bias or t.digital_bias or t.in_trans or t.out_trans
                or t.input_range is not None or t.out_scaling_alpha is not None
                or t.analog_ctx.use_indexed
                or t.analog_ctx.digital_grad_use_pre_update
                or getattr(t.rpu_config, "logical_read_transfer", False)
                for t in tiles
            )
        ):
            return super()._read(x, pre_gelu)
        return _LayerRead.apply(x, pre_gelu, self, *(tile.analog_ctx for tile in tiles))


class _EmbeddingRead(Function):
    @staticmethod
    def forward(ctx, ids, embedding, *contexts):
        head = embedding.head
        tiles = head.physical_tiles()
        col_count = len(head.cols)
        flat = ids.reshape(-1)
        partitions = torch.div(flat, head.size, rounding_mode="floor")
        order = partitions.argsort(stable=True)
        ordered_ids = flat[order]
        local_ids = ordered_ids.remainder(head.size) if embedding.share_route_inputs else None
        counts = torch.bincount(partitions, minlength=len(head.rows)).tolist()
        routes = []
        start = 0
        for ri, count in enumerate(counts):
            if count:
                stop = start + count
                indices = order[start:stop]
                if local_ids is None:
                    local = ordered_ids[start:stop] - head.rows[ri]
                else:
                    local = local_ids[start:stop]
                routes.extend((ri * col_count + ci, indices, local) for ci in range(col_count))
            start += count

        result = flat.new_empty((flat.numel(), head.in_features), dtype=contexts[0].dtype)
        for group in _groups(routes, head.read_group_size):
            # Match the serial per-tile chunk sizes and token order.
            chunk = embedding.chunk_size
            native_chunk = getattr(head, "native_row_chunk", 0)
            for offset in range(0, max(local.numel() for _, _, local in group), chunk):
                active = []
                operands = []
                shared = {} if embedding.share_route_inputs and col_count > 1 else None
                for i, indices, local in group:
                    local_chunk = local[offset:offset + chunk]
                    if local_chunk.numel():
                        width = tiles[i].out_size
                        key = (id(local), width)
                        onehot = shared.get(key) if shared is not None else None
                        if onehot is None:
                            onehot = result.new_zeros((local_chunk.numel(), width))
                            onehot.scatter_(1, local_chunk[:, None], 1.0)
                            if shared is not None:
                                shared[key] = onehot
                        active.append((i, indices[offset:offset + chunk]))
                        operands.append(onehot)
                reads = read_many(
                    [tiles[i] for i, _ in active], operands, backward=True, row_chunk=native_chunk,
                    pack_backward_inputs=head.pack_backward_inputs, batch_adc=head.batch_adc,
                    batch_gemm=head.batch_gemm, fuse_gemm_adc=head.fuse_gemm_adc,
                )
                for (i, indices), values in zip(active, reads):
                    col = head.cols[i % col_count]
                    result[:, col:col + tiles[i].in_size].index_copy_(0, indices, values)

        ctx.routes = routes
        ctx.embedding = embedding
        return result.reshape(*ids.shape, head.in_features)

    @staticmethod
    def backward(ctx, errors):
        head = ctx.embedding.head
        tiles = head.physical_tiles()
        col_count = len(head.cols)
        flat = errors.reshape(-1, errors.shape[-1])
        for i, indices, local in ctx.routes:
            tile = tiles[i]
            col = head.cols[i % col_count]
            source = flat[:, col:col + tile.in_size].index_select(0, indices)
            gradient = source.new_zeros((tile.out_size, tile.in_size))
            gradient.index_add_(0, local, source)
            _accumulate(tile.analog_ctx, gradient)
        return None, None, *([None] * len(tiles))


class BatchedTiledEmbedding(TiledEmbedding):
    share_route_inputs = True

    def forward(self, ids):
        head = self.head
        if not (isinstance(head, BatchedTiledLinear) and ids.is_cuda and ids.numel()):
            return super().forward(ids)
        tiles = head.physical_tiles()
        if not _native_tiles(tiles, True):
            return super().forward(ids)
        return _EmbeddingRead.apply(ids, self, *(tile.analog_ctx for tile in tiles))
