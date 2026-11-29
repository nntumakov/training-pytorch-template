from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn


def load_weights(model: nn.Module, path: str | Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))


def write_checkpoint(state: dict[str, object], path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
