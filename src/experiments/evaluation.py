from collections.abc import Callable, Sequence
from contextlib import ExitStack
from logging import Logger
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from src.datasets.utils.core import get_dataloaders
from src.logger import BaseWriter
from src.logger.events import run_stage
from src.logger.runtime import run_logger, writer_diagnostics
from src.trainer import BaseInferencer, Inferencer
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
    logger: Logger | None = None,
    writer: BaseWriter | None = None,
    inferencer_factory: Callable[..., BaseInferencer] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate fitted weights in memory or load the configured checkpoint."""
    with ExitStack() as stack:
        logger = logger or stack.enter_context(run_logger("evaluate"))
        if writer is not None:
            stack.enter_context(writer_diagnostics(logger, writer))
        with run_stage(logger, "evaluation") as stage:
            device = resolve_device(config.inferencer.device)
            stage["device"] = device
            seed = config.inferencer.get("seed")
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
            loaders, transforms = get_dataloaders(
                config,
                device,
                splits=splits,
                training=False,
                logger=logger,
            )
            if inferencer_factory is None:
                recipe = config.inferencer.get("factory")
                inferencer_factory = (
                    Inferencer
                    if recipe is None
                    else instantiate(recipe, _partial_=True)
                )
            metrics = inferencer_factory(
                model=model.to(device),
                config=config,
                device=device,
                dataloaders=loaders,
                save_path=output_dir,
                metrics=instantiate(config.metrics),
                batch_transforms=transforms,
                skip_model_load=fitted,
                logger=logger,
                writer=writer,
            ).run_inference()
            stage["partitions"] = len(metrics)
            return metrics


def flatten_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        f"{split}_{name}": value
        for split, scores in metrics.items()
        for name, value in scores.items()
    }
