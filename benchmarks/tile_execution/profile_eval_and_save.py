"""Measure the frozen trainer's evaluation and checkpoint intervals separately."""

from functools import wraps
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import torch


STAGES = {
    "estimate_loss": "evaluation",
    "_checkpoint_payload": "checkpoint_payload",
    "_atomic_torch_save": "checkpoint_write",
}


def timed_stage(function):
    stage = STAGES[function.__name__]
    trainer_globals = unwrap(function).__globals__

    @wraps(function)
    def measure(*args, **kwargs):
        torch.cuda.synchronize()
        start = perf_counter()
        value = function(*args, **kwargs)
        torch.cuda.synchronize()
        step = trainer_globals["iter_num"]
        record = dict(stage=stage, step=step, seconds=perf_counter() - start)
        if stage == "checkpoint_write":
            path = Path(args[1])
            record.update(file=path.name, bytes=path.stat().st_size)
        print("RPU_STUDY_STAGE " + json.dumps(record), flush=True)
        return value

    return measure
