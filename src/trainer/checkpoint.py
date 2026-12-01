from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

import torch
from torch import nn


def load_weights(model: nn.Module, path: str | Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))


def write_checkpoint(state: dict[str, object] | Path, path: Path) -> None:
    """Publish serialized state or a copy of a checkpoint with an atomic rename."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        if isinstance(state, Path):
            copyfile(state, temp_path)
        else:
            torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
