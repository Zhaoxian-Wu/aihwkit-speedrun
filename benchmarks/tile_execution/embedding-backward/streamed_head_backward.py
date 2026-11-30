"""Experimental bounded L2 normalization for the single-column vocabulary head."""

from itertools import chain
from pathlib import Path
import runpy
import sys

import torch


def normalize_head_group(errors, layer, group, exact_nonzero_scale):
    """Return operands and scales in the original reverse tile order."""
    first = layer.rows[group[-1]]
    last = layer.rows[group[0]]
    result = []

    def normalize(values):
        energy = values.float().square().sum(dim=-1, keepdim=True)
        scale, active = exact_nonzero_scale(energy, values.dtype)
        values = torch.where(active, values / scale, 0.0)
        return zip(values.unbind(), scale.contiguous().unbind(), active.contiguous().unbind())

    if last + layer.size > errors.shape[-1]:
        result.extend(normalize(errors[..., last:].unsqueeze(0)))
        end = last
    else:
        end = last + layer.size

    if end > first:
        band = errors[..., first:end].unflatten(-1, (-1, layer.size)).movedim(-2, 0)
        result.extend(reversed(list(normalize(band))))
    return result


def streamed_backward(ctx, errors, executor, read_group_size=None, read_many=None,
                      first_group_size=0):
    layer = ctx.layer
    inputs, = ctx.saved_tensors
    tiles = layer.physical_tiles()
    executor._accumulate_weight_gradients(layer, tiles, inputs, errors)
    grad_input = torch.empty_like(inputs, memory_format=torch.contiguous_format)
    read = executor.read_many if read_many is None else read_many
    group_size = layer.read_group_size if read_group_size is None else read_group_size

    order = list(reversed(range(len(tiles))))
    groups = executor._groups(order[first_group_size:], group_size)
    if first_group_size:
        groups = chain((order[:first_group_size],), groups)
    for group in groups:
        normalized = [
            value
            for block in executor._groups(group, layer.read_group_size)
            for value in normalize_head_group(errors, layer, block, executor._exact_nonzero_scale)
        ]
        operands, scales, masks = zip(*normalized)
        group_tiles = [tiles[i] for i in group]
        partials = read(
            group_tiles, operands, backward=True,
            row_chunk=getattr(layer, "native_row_chunk", 0),
            pack_backward_inputs=layer.pack_backward_inputs, batch_adc=layer.batch_adc,
            batch_gemm=layer.batch_gemm, fuse_gemm_adc=layer.fuse_gemm_adc,
        )

        for start in range(0, len(group), 32):
            stop = start + 32
            block = partials[start:stop]
            block_scales, block_masks = scales[start:stop], masks[start:stop]
            reducer = executor._reducer(group_tiles[start:stop], layer.fuse_read_outputs)
            overwrite = [i == len(tiles) - 1 for i in group[start:stop]]
            if reducer and all(partial.is_contiguous() for partial in block):
                reducer(
                    grad_input.view(-1, layer.in_features),
                    [p.reshape(-1, p.shape[-1]) for p in block],
                    [0] * len(block), overwrite, [], list(block_scales), list(block_masks),
                )
            else:
                for partial, scale, mask, fresh in zip(block, block_scales, block_masks, overwrite):
                    value = torch.where(mask, scale * partial, 0.0)
                    if fresh:
                        grad_input.copy_(value)
                    else:
                        grad_input.add_(value)
        del normalized, operands, scales, masks, partials, block, block_scales, block_masks

    return grad_input, None, None, *([None] * len(tiles))


def layer_read_class(executor, read_plan=None):
    original = executor._LayerRead

    class StreamedHeadRead(original):
        @staticmethod
        def backward(ctx, errors):
            layer = ctx.layer
            if (
                errors.dtype == torch.float32 and layer.cols == [0]
                and layer.size == 128 and len(layer.rows) > 1
                and all(block.backward_mode == executor.BACKWARD_L2 for block in layer.blocks)
            ):
                if read_plan is None:
                    return streamed_backward(ctx, errors, executor)
                return streamed_backward(ctx, errors, executor, *read_plan(layer, errors))
            return original.backward(ctx, errors)

    return StreamedHeadRead


if __name__ == "__main__":
    import executor

    executor._LayerRead = layer_read_class(executor)
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")
