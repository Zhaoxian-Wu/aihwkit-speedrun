"""Verify that compact checkpoint collection removes only BM read diagnostics."""

from copy import deepcopy
from io import BytesIO
import torch

from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import ConstantStepDevice, SingleRPUConfig
from aihwkit.simulator.parameters import BoundManagementType, NoiseManagementType, PulseType
from aihwkit.simulator.rpu_base import tiles

from compact_checkpoint import checkpoint_payload

BM_STATS = {"rounds", "batch", "gain", "scale", "status", "failures", "completion_round",
            "final_clipped_coordinates"}


def native_differences(first, second):
    unequal = {}
    for key in first.keys() | second.keys():
        if key not in first or key not in second:
            unequal[key] = "missing"
            continue
        if first.get(key) == second.get(key):
            continue
        x = torch.tensor(first[key], dtype=torch.float64)
        y = torch.tensor(second[key], dtype=torch.float64)
        if not torch.equal(x.view(torch.int64), y.view(torch.int64)):
            unequal[key] = (x.shape, y.shape, x[:3].tolist(), y[:3].tolist())
    return unequal


def run_check(bits):
    cfg = SingleRPUConfig(device=ConstantStepDevice(
        construction_seed=31, dw_min=1 / 1024, dw_min_dtod=0.0, dw_min_std=0.0,
        w_min=-2.0, w_max=2.0, w_min_dtod=0.0, w_max_dtod=0.0, up_down_dtod=0.0,
    ))
    cfg.mapping.max_input_size = cfg.mapping.max_output_size = 2**30
    cfg.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    for io in (cfg.forward, cfg.backward):
        io.is_perfect = False
        io.bm_per_vector = True
        io.noise_management = NoiseManagementType.ABS_MAX
        io.bound_management = BoundManagementType.ITERATIVE
        io.inp_noise = io.out_noise = 0.0
        io.inp_res = io.out_res = 1 / (2**bits - 2)
        io.inp_sto_round = io.out_sto_round = False
        io.out_bound = 0.5
        io.max_bm_factor = 8
    layer = AnalogLinear(128, 127, bias=False, rpu_config=cfg).cuda()
    tile = layer.analog_module
    tile.set_weights(torch.full((127, 128), 0.75), apply_weight_scaling=False)
    vectors = torch.ones((12288, 128), device="cuda")
    errors = torch.ones((12288, 127), device="cuda")
    tile.joint_forward(vectors, is_test=True)
    tile.backward(errors)

    full_dump = tile.tile.dump_extra()
    capture = checkpoint_payload(layer.state_dict)
    original = layer.state_dict()
    compact = capture()
    assert not native_differences(tile.tile.dump_extra(), full_dump)
    assert tiles.CudaAnalogTile.set_dump_bm_diagnostics(True)
    assert original.keys() == compact.keys()
    expected = {f"rpucuda.{direction}_iom.bm_{field}"
                for direction in ("f", "b") for field in BM_STATS}
    assert expected <= full_dump.keys()
    compact_tile, = (state for state in compact.values()
                     if isinstance(state, dict) and "state_extra" in state)
    extras = compact_tile["state_extra"]
    retained = {key: value for key, value in full_dump.items() if key not in expected}
    assert not native_differences(extras, retained)

    restored = []
    for payload in (original, original, compact):
        buffer = BytesIO()
        torch.save(payload, buffer)
        buffer.seek(0)
        target = AnalogLinear(128, 127, bias=False, rpu_config=deepcopy(cfg))
        target.load_state_dict(torch.load(buffer, map_location="cuda:0", weights_only=False))
        restored.append(target.cuda())
    a, reference, b = [target.analog_module for target in restored]
    values = [(target.joint_forward(vectors), target.backward(errors))
              for target in (a, reference, b)]
    for result in values[1:]:
        for first, second in zip(values[0], result):
            assert torch.equal(first.view(torch.int32), second.view(torch.int32))
    control = native_differences(a.tile.dump_extra(), reference.tile.dump_extra())
    observed = native_differences(a.tile.dump_extra(), b.tile.dump_extra())
    # AbsMax uses a separate Maximizer. These two initial scalar buffers are
    # allocated without values and already vary across two full restores.
    scratch = {f"rpucuda.{direction}_iom.noise_manager.{field}"
               for direction in ("f", "b") for field in ("dev_scale_values", "dev_nzeros_value")}
    for differences in (control, observed):
        assert differences.keys() <= scratch, differences
        assert all(pair[:2] == ((1,), (1,)) for pair in differences.values()), differences
    for target in (a, reference, b):
        target.update(vectors[:1], errors[:1])
    weights = a.tile.get_weights()
    assert not torch.equal(weights, tile.tile.get_weights())
    for other in (reference, b):
        assert torch.equal(weights, other.tile.get_weights())
        assert torch.equal(a.tile.get_hidden_parameters(), other.tile.get_hidden_parameters())
    print(f"Compact {bits}-bit 12,288-row checkpoint restored identical reads and physical update")


if __name__ == "__main__":
    for quantization in (7, 16):
        run_check(quantization)
