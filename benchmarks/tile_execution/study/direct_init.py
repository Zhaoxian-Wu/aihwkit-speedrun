"""Build the SAMP physical grid from digital weights and tile-local devices."""

from contextlib import contextmanager
from copy import deepcopy
from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from aihwkit.nn import AnalogLinear
from aihwkit.nn import conversion
import samp_tiled
import scaled_analog_linear as logical

from executor import BatchedTiledLinear, per_vector_config


class DirectTiledLinear(samp_tiled.TiledLinear):
    """Construct each physical block before programming its weight slice."""

    @torch.no_grad()
    def __init__(self, source, name, size, config_factory, parent_config, seed, options):
        nn.Module.__init__(self)
        if source.bias is not None:
            raise ValueError(f"SAMP tiling expects a bias-free linear layer: {name}")

        self.in_features = source.in_features
        self.out_features = source.out_features
        self.layer_name = name
        self.size = size
        self.rows = list(range(0, self.out_features, size))
        self.cols = list(range(0, self.in_features, size))
        self.blocks = nn.ModuleList()
        self.forward_mode = options[
            "gelu_forward_mode" if name.endswith("mlp.c_proj") else "ordinary_forward_mode"
        ]
        self.eps = options["eps"]
        self.tail_sigma = options["tail_sigma"]
        self.initialization_max_error = 0.0
        backward_mode = options["ordinary_backward_mode"]
        if name == "lm_head":
            backward_mode = logical.BACKWARD_L2
        scale_rule = options["scale_rule"]
        scale = (
            float(options["fixed_logical_scale"]) if scale_rule == "fixed"
            else logical.fixed_output_scale(
                options["n_layer"], self.in_features, name.endswith("c_proj"), options["omega"],
                options["conductance_bound"], options["logical_init_mode"],
            )
        )

        for row in self.rows:
            for col in self.cols:
                outputs = min(size, self.out_features - row)
                inputs = min(size, self.in_features - col)
                shape = SimpleNamespace(in_features=inputs, out_features=outputs)
                config = config_factory(name, shape, deepcopy(parent_config))
                block_name = f"{name}/r{row}/c{col}"
                logical.set_rpu_construction_seed(config, seed, block_name)
                linear = AnalogLinear(inputs, outputs, bias=False, rpu_config=config)
                intended = source.weight[row:row + outputs, col:col + inputs].detach()
                # The freshly sampled device bounds are part of this tile's initialization.
                hidden = linear.analog_module.get_hidden_parameters()
                if "min_bound" in hidden and "max_bound" in hidden:
                    intended = intended.to(hidden["min_bound"])
                    intended = intended.minimum(hidden["max_bound"]).maximum(hidden["min_bound"])
                linear.set_weights(intended, apply_weight_scaling=False)
                actual, _ = linear.get_weights(apply_weight_scaling=False)
                error = (actual - intended.to(actual)).abs().max().item()
                self.initialization_max_error = max(self.initialization_max_error, error)
                block = logical.LogicalAnalogLinear(
                    linear, output_scale=scale, omega=options["omega"],
                    forward_mode=self.forward_mode, backward_mode=backward_mode, eps=self.eps,
                    tail_sigma=self.tail_sigma,
                    backward_window_sigma=options["backward_window_sigma"],
                    forward_input_bound=config.forward.inp_bound,
                    forward_output_bound=config.forward.out_bound,
                    backward_input_bound=config.backward.inp_bound,
                    backward_output_bound=config.backward.out_bound, layer_name=block_name,
                )
                block.scale_rule = scale_rule
                self.blocks.append(block)
        if self.initialization_max_error != 0.0:
            raise RuntimeError(
                f"{name}: physical initialization error {self.initialization_max_error}"
            )
        self.to(source.weight.device)


class DirectBatchedTiledLinear(DirectTiledLinear, BatchedTiledLinear):
    """Use tile-local construction and the existing batched read executor."""


class DirectInitialization:
    """Defer physical conversion until the frozen trainer has its SAMP settings."""

    def __init__(self, *, batched: bool):
        self.layer_type = DirectBatchedTiledLinear if batched else DirectTiledLinear
        self.constructed = False
        self._plan = None
        self._convert = conversion.convert_to_analog
        self._wrap = logical.wrap_logical_analog_linears

    @contextmanager
    def install(self):
        with patch.object(conversion, "convert_to_analog", self.convert), patch.object(
            logical, "wrap_logical_analog_linears", self.wrap,
        ):
            yield

    def convert(self, model, rpu_config, *args, **kwargs):
        # The standard converter calls itself recursively with positional arguments.
        if not args and not kwargs.get("module_name"):
            factory = kwargs.get("specific_rpu_config_fun")
            settings = getattr(factory, "__globals__", {})
            supported = (
                settings.get("ABLATION_PROFILE") == "s_out" and settings.get("LOGICAL_SCALED_MVM")
                and settings.get("LOGICAL_SCALE_RULE") in {"variance", "fixed"}
                and not settings.get("GELU_EXACT_ROW_SUM") and not settings.get("LINEAR_HADAMARD")
                and settings.get("MVM_RECOMPUTE") == "native"
                and not settings.get("LM_HEAD_BACKWARD_SPLIT")
                and not rpu_config.mapping.weight_scaling_omega
            )
            self.constructed = False
            self._plan = None
            if supported:
                excludes = set(kwargs.get("exclude_modules") or ())
                names = tuple(name for name, child in model.named_modules()
                              if type(child) is nn.Linear and name not in excludes)
                kwargs["exclude_modules"] = [*excludes, *names]
                self._plan = (names, rpu_config, per_vector_config(factory),
                              settings["SAMP_ARRAY_SIZE"], settings["RPU_CONSTRUCTION_SEED"])
        return self._convert(model, rpu_config, *args, **kwargs)

    def wrap(self, model, *args, **kwargs):
        model = self._wrap(model, *args, **kwargs)
        if self._plan is None:
            return model
        names, base_config, factory, size, seed = self._plan
        bound = signature(self._wrap).bind(model, *args, **kwargs)
        bound.apply_defaults()
        for name in names:
            parent, _, leaf = name.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            source = getattr(owner, leaf)
            parent_config = factory(name, source, deepcopy(base_config))
            layer = self.layer_type(
                source, name, size, factory, parent_config, seed, bound.arguments,
            )
            setattr(owner, leaf, layer)
        self._plan = None
        self.constructed = True
        print("SAMP physical tiles initialized directly with tile-local device variation",
              flush=True)
        return model
