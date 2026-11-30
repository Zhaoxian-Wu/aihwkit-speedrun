"""Make both benchmark executors restore the same saved start state per grid."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import Module


def restore_initial_model(model: Module, path: Path) -> None:
    """Capture an empty-training model once and restore it for every arm."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            temporary = Path(staged.name)
            try:
                torch.save(model.state_dict(), staged)
                staged.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    model.load_state_dict(torch.load(path, weights_only=False))
