"""Bound cross-entropy temporaries without changing physical tile batch sizes."""

from pathlib import Path
import runpy
import sys

import torch
from torch.nn import functional as F


ATEN = torch.ops.aten
MEAN = 1
IGNORE = -1


class ChunkedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, chunk):
        reduced_inputs = logits.new_empty((logits.shape[0], 1))
        ignored = targets == IGNORE
        for start in range(0, logits.shape[0], chunk):
            stop = start + chunk
            values = ATEN._log_softmax.default(logits[start:stop], 1, False)
            indices = targets[start:stop].masked_fill(ignored[start:stop], 0)
            torch.gather(values, 1, indices[:, None], out=reduced_inputs[start:stop])
        reduced_targets = torch.zeros_like(targets).masked_fill_(ignored, IGNORE)
        loss, weight = ATEN.nll_loss_forward.default(
            reduced_inputs, reduced_targets, None, MEAN, IGNORE,
        )
        ctx.chunk = chunk
        ctx.save_for_backward(logits, targets, weight)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, loss_gradient):
        logits, targets, weight = ctx.saved_tensors
        gradient = torch.empty_like(logits)
        for start in range(0, logits.shape[0], ctx.chunk):
            stop = start + ctx.chunk
            values = ATEN._log_softmax.default(logits[start:stop], 1, False)
            incoming = ATEN.nll_loss_backward.default(
                loss_gradient, values, targets[start:stop], None, MEAN, IGNORE, weight,
            )
            ATEN._log_softmax_backward_data.out(
                incoming, values, 1, logits.dtype, out=gradient[start:stop],
            )
        return gradient, None, None


def install():
    original = F.cross_entropy
    announced = False

    def cross_entropy(logits, targets, *args, **kwargs):
        nonlocal announced
        if (
            not args and kwargs == {"ignore_index": IGNORE}
            and torch.is_grad_enabled() and logits.requires_grad and logits.is_cuda
            and logits.dtype == torch.float32 and logits.ndim == 2 and logits.is_contiguous()
            and logits.shape[0] >= 32768 and logits.shape[1] >= 32768
            and targets.dtype == torch.int64 and targets.shape == logits.shape[:1]
        ):
            if not announced:
                print(f"Chunked cross-entropy, logits {tuple(logits.shape)}, 1024 rows per chunk",
                      flush=True)
                announced = True
            return ChunkedCrossEntropy.apply(logits, targets, 1024)
        return original(logits, targets, *args, **kwargs)

    F.cross_entropy = cross_entropy


if __name__ == "__main__":
    install()
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")
