"""Run the frozen SAMP workload with the active AIHWKit installation."""

import argparse
import ast
from importlib import import_module
from pathlib import Path
import runpy
import sys


def reuse_bulk_registration(source: Path) -> None:
    transform = runpy.run_path(str(source))["transform"]
    module = import_module("MixedPrecisionOptim.MpOptimizerMixin")
    path = Path(module.__file__)
    tree = ast.parse(transform(path.read_text()), filename=str(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "MpOptimizerMixin")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == "regroup_param_groups")
    code = compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec")
    definitions = {}
    exec(code, vars(module), definitions)
    module.MpOptimizerMixin.regroup_param_groups = definitions[method.name]


def main() -> None:
    import torch

    from aihwkit.simulator import rpu_base

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--registration-patch", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if not rpu_base.cuda.is_compiled() or not torch.cuda.is_available():
        parser.error("The active AIHWKit installation and device must support CUDA")
    native = Path(rpu_base.__file__).resolve()
    print(f"CUDA native path: {native}", flush=True)
    sys.path.insert(0, str(options.trainer.resolve(strict=True)))
    if options.registration_patch:
        reuse_bulk_registration(options.registration_patch.resolve(strict=True))
    script = options.script.resolve(strict=True)
    sys.argv = [str(script), *options.args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
