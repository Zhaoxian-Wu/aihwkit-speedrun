"""Audit matching initial physical state and real writes after the Tiny timing run."""

from collections import Counter, defaultdict

import torch


WEIGHT = "analog_tile_weights"
HIDDEN = "analog_tile_hidden_parameters"
NAMES = "analog_tile_hidden_parameter_names"


def tile_states(model):
    return {key: state for key, state in model.items()
            if isinstance(state, dict) and isinstance(state.get(WEIGHT), torch.Tensor)}


def by_layer(tiles):
    groups = defaultdict(dict)
    for key, state in tiles.items():
        layer, found, suffix = key.partition(".blocks.")
        assert found
        groups[layer][int(suffix.split(".", 1)[0])] = state
    return groups


def same_bits(first, second):
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    return torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))


def load(file):
    return torch.load(file, map_location="cpu", mmap=True, weights_only=False)


def check_start(partitioned, unpartitioned, size, expected_layers=9):
    tiles = by_layer(partitioned)
    full = by_layer(unpartitioned)
    assert tiles.keys() == full.keys() and len(full) == expected_layers
    checked = 0
    for layer, only_tile in full.items():
        assert list(only_tile) == [0]
        original = only_tile[0]
        n_out, n_in = original[WEIGHT].shape
        offsets = [(row, col) for row in range(0, n_out, size) for col in range(0, n_in, size)]
        assert len(tiles[layer]) == len(offsets)
        for idx, (row, col) in enumerate(offsets):
            part = tiles[layer][idx]
            assert part[NAMES] == original[NAMES]
            for field in (WEIGHT, HIDDEN):
                expected = original[field][..., row:row + size, col:col + size]
                assert same_bits(part[field], expected), (layer, idx, field)
            checked += 1
    assert checked == len(partitioned)
    return checked


def check_end(root, initial, batch, expected_steps):
    assert "tokens per iteration will be: 491,520" in (root / "train.log").read_text()
    checkpoint = load(root / "checkpoints" / "ckpt.pt")
    assert checkpoint["iter_num"] == expected_steps
    assert checkpoint["execution_state"] == dict(
        world_size=1, batch_size=batch, local_accumulation=480 // batch,
    )
    post = tile_states(checkpoint["model"])
    assert initial.keys() == post.keys()
    clocks = Counter(int(state["mp_transfer_steps"])
                     for state in checkpoint["optimizer"]["state"].values()
                     if "mp_transfer_steps" in state)
    assert clocks == {expected_steps: len(initial)}
    changed = sum(not same_bits(state[WEIGHT], post[key][WEIGHT]) for key, state in initial.items())
    assert changed > 0
    runtime = checkpoint["runtime_state"]
    assert runtime["data_generator_states"] and len(runtime["prefetched_batch"]) == 2
    return dict(tiles=len(initial), changed=changed, transfer_clock=expected_steps), runtime


def check_data(first, second):
    a = first["data_generator_states"]
    b = second["data_generator_states"]
    assert a.keys() == b.keys()
    assert all(same_bits(a[name], b[name]) for name in a)
    batches = zip(first["prefetched_batch"], second["prefetched_batch"])
    assert all(same_bits(x, y) for x, y in batches)
