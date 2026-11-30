"""Group the independent digital work of the frozen SAMP AdamW optimizer."""

from collections.abc import Iterable, Iterator
from itertools import groupby, islice
from typing import Any

import torch
from torch.optim import AdamW

from aihwkit.optim.context import AnalogContext
from aihwkit.simulator.configs.devices import FloatingPointDevice
from aihwkit.simulator.tiles import AnalogTile
from MixedPrecisionOptim.AdamW import MpAdamW
from MixedPrecisionOptim.MpOptimizerMixin import _RESIDUAL_KEY, _TRANSFER_STEPS_KEY

from writes import submit_write_inputs


class GroupedDigitalAdamW(AdamW):
    """Reuse AdamW foreach for independent BUFFER proxies with identical options."""

    @staticmethod
    def _key(group: dict[str, Any], proxy_ids: set[int]) -> tuple | None:
        params = group["params"]
        if len(params) != 1 or id(params[0]) not in proxy_ids:
            return None
        param = params[0]
        if (
            param.device.type != "cuda" or param.dtype != torch.float32
            or not param.is_contiguous() or not param.grad.is_contiguous()
            or group["foreach"] is False or group["fused"]
            or group["capturable"] or group["differentiable"]
            or group["weight_decay"] != 0.0
        ):
            return None
        # Keep tensor-valued learning rates or betas in their original groups.
        numbers = (group["lr"], *group["betas"], group["eps"])
        if any(type(value) not in (int, float) for value in numbers):
            return None
        return (
            param.device, *numbers, group["amsgrad"], group["maximize"], group["foreach"],
            group["fused"], group["decoupled_weight_decay"],
        )

    @staticmethod
    def step(optimizer: MpAdamW, **kwargs: Any) -> Any:
        original = optimizer.param_groups
        groups = []
        grouped = {}
        proxy_ids = (
            set() if optimizer._ddp_prepared
            else {id(proxy) for proxy in optimizer._mp_proxies.values()}
        )
        for group in original:
            key = GroupedDigitalAdamW._key(group, proxy_ids)
            if key is None:
                groups.append(group)
            elif key in grouped:
                grouped[key]["params"].extend(group["params"])
            else:
                entry = dict(group, params=list(group["params"]))
                groups.append(entry)
                grouped[key] = entry
        optimizer.param_groups = groups
        try:
            step = AdamW.step
            if getattr(step, "hooked", False):
                step = step.__wrapped__
            return step(optimizer, **kwargs)
        finally:
            optimizer.param_groups = original


def chunks(items: Iterable[AnalogContext], limit: int) -> Iterator[list[AnalogContext]]:
    stream = iter(items)
    while group := list(islice(stream, limit)):
        yield group


class BatchedMpAdamW(MpAdamW):
    """Batch nominal transfer math and issue the original per-tile physical writes."""

    digital_optimizer_cls = GroupedDigitalAdamW
    transfer_batch_size = 16

    def _transfer_key(self, param: AnalogContext) -> tuple | None:
        tile = param.analog_tile
        if type(tile) is not AnalogTile or not tile.is_cuda or tile.input_range is not None:
            return None
        residual = param.data
        mapping = tile.get_mapping_scales()
        if residual.dtype != torch.float32 or not residual.is_contiguous() or mapping is None:
            return None
        if mapping.dtype != residual.dtype or mapping.device != residual.device:
            return None
        device = self._get_RPU_device(tile.rpu_config)
        if isinstance(device, FloatingPointDevice) or device.dw_min == 0.0:
            return None
        return (
            residual.device, tuple(residual.shape), mapping.numel(),
            float(device.dw_min), int(tile.rpu_config.update.desired_bl),
        )

    def _transfer_group(self, group: list[AnalogContext], dw_min: float, max_pulses: int) -> None:
        residuals = [param.data for param in group]
        scale = torch.stack([
            p.analog_tile.get_mapping_scales().detach().reshape(-1, 1) for p in group
        ])
        granularity = scale.abs() * dw_min
        increments = torch.stack(residuals).div_(granularity).trunc_()
        increments.clamp_(min=-max_pulses, max=max_pulses).mul_(granularity)
        commands = list(increments.unbind())
        transfer = self._update_mapping_tile
        tiles = [param.analog_tile for param in group]
        prepare = getattr(transfer, "prepare_inputs", None)
        prepared = prepare(tiles, increments, scale) if prepare else None
        completed = [0]
        try:
            if prepared is None:
                for tile, command in zip(tiles, commands):
                    transfer(tile, command)
                    completed[0] += 1
            else:
                eye, physical = prepared
                submit_write_inputs(tiles, eye, physical, completed)
        finally:
            # If a write raises, settle only commands that were submitted.
            submitted = completed[0]
            if submitted:
                torch._foreach_sub_(residuals[:submitted], commands[:submitted])
                for param, residual in zip(group[:submitted], residuals[:submitted]):
                    state = self.state[param]
                    state[_RESIDUAL_KEY] = residual
                    state[_TRANSFER_STEPS_KEY] = int(state[_TRANSFER_STEPS_KEY]) + 1

    def _transfer_pending_updates(self, active_params: list[AnalogContext]) -> None:
        if self._ddp_prepared or self.freeze_analog_weight or not self._ddp_is_update_rank():
            super()._transfer_pending_updates(active_params)
            return
        # Consecutive compatible tiles can share the digital calculation. Keep
        # native submissions in the original order, including fallback tiles.
        for key, params in groupby(active_params, key=self._transfer_key):
            for group in chunks(params, self.transfer_batch_size):
                if key is None or len(group) == 1:
                    for param in group:
                        self._transfer_one(param, self.state[param])
                else:
                    self._transfer_group(group, key[-2], key[-1])
        for _, param in self._iter_analog_params():
            param.analog_tile.post_update_step()
        self._ddp_finish_step()
