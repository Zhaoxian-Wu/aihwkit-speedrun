"""Bound dense head storage while retaining one physical read per vector group."""

import ast
from pathlib import Path
import runpy
import sys

import torch

from aihwkit.simulator.tiles import AnalogTile


def bounded_error(error, scale_for_energy, mapping):
    prepared = torch.empty_like(error)
    torch.square(error, out=prepared)
    scale, active = scale_for_energy(prepared.sum(-1, keepdim=True), error.dtype)
    torch.div(error, scale, out=prepared)
    prepared.masked_fill_(~active, 0.0)
    if mapping is not None:
        prepared.mul_(mapping)
    return prepared, scale, active


def install_head(module):
    operation = module._LogicalAnalogMVMFunction
    original_forward = operation.forward
    original_backward = operation.backward
    announced = False

    @torch.no_grad()
    def forward(ctx, analog_ctx, raw_input, bare_input, inverse_scale, zero_point, active,
                output_scale, learned, tile, correction, backward_norm, eps, owner):
        nonlocal announced
        if (
            type(tile) is not AnalogTile or tile.out_size < 32768 or not tile.is_cuda
            or bare_input.dtype != torch.float32 or tile.input_range is not None
            or tile.in_trans or tile.out_trans or tile.analog_bias or tile.digital_bias
            or tile.out_scaling_alpha is not None
            or hasattr(tile.rpu_config.pre_post, "periph_quant")
            or correction or learned or backward_norm != module.BACKWARD_L2
            or owner._diagnostics_enabled or owner.read_range_enabled
            or owner.read_interpolation_enabled
            or getattr(owner, "channel_recompute_mode", "native") != "native"
            or getattr(tile.rpu_config, "logical_read_transfer", False)
        ):
            return original_forward(
                ctx, analog_ctx, raw_input, bare_input, inverse_scale, zero_point, active,
                output_scale, learned, tile, correction, backward_norm, eps, owner,
            )

        ctx.analog_ctx = analog_ctx
        ctx.analog_tile = tile
        ctx.backward_norm = int(backward_norm)
        ctx.eps = float(eps)
        ctx.owner = owner
        ctx.learned_output_scale = False
        ctx.weight_error_scale = None
        ctx.compact_dense_head = True
        ctx.save_for_backward(raw_input, output_scale)
        if not announced:
            print(f"Compact dense vocabulary outputs for {tile.out_size} channels", flush=True)
            announced = True

        is_test = not tile.training
        input_ = tile.pre_forward(bare_input, bare_input.dim() - 1, is_test, None)
        result = tile.tile.forward(
            input_, False, False, False, is_test, tile.non_blocking,
        )
        if tile.mapping_scales is not None:
            view = tile.get_tensor_view(result.dim(), result.dim() - 1)
            result.mul_(tile.get_mapping_scales().view(view))
        result.mul_(inverse_scale)
        result.mul_(output_scale)
        result.masked_fill_(~active, 0.0)
        return result

    @torch.no_grad()
    def backward(ctx, error):
        if not (getattr(ctx, "compact_dense_head", False) and error.is_contiguous()
                and error.dtype == torch.float32):
            return original_backward(ctx, error)
        inputs, output_scale = ctx.saved_tensors
        tile = ctx.analog_tile
        module.accumulate_logical_gradient(ctx.analog_ctx, inputs, error)
        mapping = tile.get_mapping_scales() if tile.mapping_scales is not None else None
        prepared, scale, active = bounded_error(error, module._exact_nonzero_scale, mapping)
        converted = tile.tile.backward(prepared, False, False, False, tile.non_blocking)
        grad_input = scale * converted
        grad_input = output_scale * grad_input
        grad_input.masked_fill_(~active, 0.0)
        return (None, grad_input, None, None, None, None, None, None, None, None, None, None, None)

    operation.forward = staticmethod(forward)
    operation.backward = staticmethod(backward)


def add_trainer_decorator(tree, module, name, alias, targets):
    definitions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    functions = [definitions[target] for target in targets]
    first = min(tree.body.index(function) for function in functions)
    tree.body.insert(first, ast.ImportFrom(
        module=module, names=[ast.alias(name=name, asname=alias)], level=0,
    ))
    for function in functions:
        function.decorator_list.insert(0, ast.Name(id=alias, ctx=ast.Load()))


def drop_unused_training_logits(source, filename, compact_checkpoint=False, profile_stages=False):
    tree = ast.parse(source, filename=filename)
    assignments = 0
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name):
            continue
        if loop.target.id != "micro_step":
            continue
        for node in ast.walk(loop):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Tuple):
                continue
            names = [getattr(item, "id", None) for item in target.elts]
            if names != ["logits", "loss"] or ast.unparse(node.value) != "model(X, Y)":
                continue
            node.targets = [target.elts[1]]
            node.value = ast.Subscript(value=node.value, slice=ast.Constant(1), ctx=ast.Load())
            assignments += 1

    deletions = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Delete):
            names = [getattr(item, "id", None) for item in node.targets]
            if names == ["logits", "loss"]:
                node.targets = [node.targets[1]]
                deletions += 1
    if (assignments, deletions) != (1, 1):
        raise ValueError(f"Unexpected training logits assignments/deletions in {filename}")
    if profile_stages:
        from profile_eval_and_save import STAGES

        add_trainer_decorator(tree, "profile_eval_and_save", "timed_stage", "_rpu_stage", STAGES)
    if compact_checkpoint:
        add_trainer_decorator(tree, "compact_checkpoint", "checkpoint_payload",
                              "_compact_bm_checkpoint", ("_checkpoint_payload",))
    return compile(ast.fix_missing_locations(tree), filename, "exec")


def main():
    import scaled_analog_linear

    install_head(scaled_analog_linear)
    original = runpy._get_code_from_file
    args = sys.argv[1:]
    options = set()
    while args and args[0] in ("--without-bm-diagnostics", "--profile-stages"):
        options.add(args[0])
        args = args[1:]
    if options:
        sys.path.insert(0, str(Path(__file__).resolve().parent))

    def get_code(filename):
        path = Path(filename)
        if path.name == "A01-train-analog.py":
            return drop_unused_training_logits(path.read_text(), str(path),
                                               "--without-bm-diagnostics" in options,
                                               "--profile-stages" in options)
        return original(filename)

    script = Path(args[0]).resolve(strict=True)
    sys.argv = [str(script), *args[1:]]
    runpy._get_code_from_file = get_code
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        runpy._get_code_from_file = original


if __name__ == "__main__":
    main()
