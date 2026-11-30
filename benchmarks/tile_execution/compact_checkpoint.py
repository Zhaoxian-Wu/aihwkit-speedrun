"""Exclude read diagnostics while collecting a training checkpoint."""

from functools import wraps

from aihwkit.simulator.rpu_base import tiles


def checkpoint_payload(function):
    @wraps(function)
    def capture(*args, **kwargs):
        set_diagnostics = tiles.CudaAnalogTile.set_dump_bm_diagnostics
        previous = set_diagnostics(False)
        try:
            return function(*args, **kwargs)
        finally:
            set_diagnostics(previous)

    return capture
