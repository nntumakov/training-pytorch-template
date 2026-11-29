from collections.abc import Sequence
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from src.datasets.utils.core import get_dataloaders
from src.trainer import Inferencer
from src.utils.init import set_random_seed


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def evaluate(
    config: DictConfig,
    *,
    model: nn.Module | None = None,
    splits: Sequence[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate fitted weights in memory or load the configured checkpoint."""
    seed = config.inferencer.get("seed")
    device = resolve_device(config.inferencer.device)
    if splits is None:
        splits = config.inferencer.get("splits")
    fitted = model is not None
    if model is None:
        if seed is not None:
            set_random_seed(seed)
        model = instantiate(config.model)
    assert model is not None
    if seed is not None:
        set_random_seed(seed)
    loaders, transforms = get_dataloaders(config, device, splits=splits, training=False)
    return Inferencer(
        model=model.to(device),
        config=config,
        device=device,
        dataloaders=loaders,
        save_path=output_dir,
        metrics=instantiate(config.metrics),
        batch_transforms=transforms,
        skip_model_load=fitted,
    ).run_inference()


def flatten_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        f"{split}_{name}": value
        for split, scores in metrics.items()
        for name, value in scores.items()
    }
