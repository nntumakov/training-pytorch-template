from collections.abc import Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from logging import DEBUG, INFO, Formatter, Logger, StreamHandler
from logging.handlers import RotatingFileHandler
from math import isfinite
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.optim import Optimizer

from src.datasets.utils.core import get_dataloaders, select_splits
from src.experiments.abstract import BaseExperiment
from src.experiments.evaluation import evaluate, flatten_metrics, resolve_device
from src.logger import BaseWriter
from src.trainer import BaseTrainer, Trainer
from src.trainer.checkpoint import load_weights, write_checkpoint
from src.utils.init import saving_init, set_random_seed
from src.utils.io import ROOT_PATH


@contextmanager
def training_logger(directory: Path) -> Generator[Logger]:
    logger = Logger("train", level=DEBUG)
    file_handler = RotatingFileHandler(
        directory / "info.log", maxBytes=10485760, backupCount=20, encoding="utf8"
    )
    file_handler.setFormatter(
        Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    file_handler.setLevel(INFO)
    stream_handler = StreamHandler()
    for handler in (file_handler, stream_handler):
        logger.addHandler(handler)
    try:
        yield logger
    finally:
        for handler in (file_handler, stream_handler):
            logger.removeHandler(handler)
            handler.close()


class TrainExperiment(BaseExperiment[nn.Module]):
    """Train one recipe and evaluate the selected weights."""

    def __init__(
        self,
        config: DictConfig,
        *,
        evaluation: DictConfig | None = None,
        final_splits: Sequence[str] | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.final_splits = tuple(final_splits) if final_splits is not None else None
        self.output_dir = output_dir
        self.checkpoint: Path | None = None
        self.selection_score: float | None = None

    def _fit(self) -> nn.Module:
        self.checkpoint = None
        self.selection_score = None
        config = deepcopy(self.config)
        settings = config.trainer
        resume_from = settings.get("resume_from")
        from_pretrained = settings.get("from_pretrained")
        if resume_from is not None and from_pretrained is not None:
            raise ValueError("Use either resume_from or from_pretrained")
        if settings.n_epochs < 1 or settings.save_period < 1:
            raise ValueError("n_epochs and save_period must be positive")
        if settings.get("epoch_len") is not None and settings.epoch_len < 1:
            raise ValueError("epoch_len must be positive or null")
        monitor = _monitor(settings.get("monitor", "off"))

        directory = (
            self.output_dir or ROOT_PATH / settings.save_dir / config.writer.run_name
        )
        directory = directory.resolve()
        saving_init(directory, config)
        set_random_seed(settings.seed)
        device = resolve_device(settings.device)
        loaders, transforms = get_dataloaders(config, device)
        model: nn.Module = instantiate(config.model)
        model.to(device)
        criterion: nn.Module = instantiate(config.loss_function)
        criterion.to(device)
        optimizer: Optimizer = instantiate(
            config.optimizer, params=(p for p in model.parameters() if p.requires_grad)
        )

        with training_logger(directory) as logger:
            logger.info(model)
            writer: BaseWriter = instantiate(
                config.writer, logger, OmegaConf.to_container(config, resolve=True)
            )
            try:
                trainer = Trainer(
                    model=model,
                    criterion=criterion,
                    metrics=instantiate(config.metrics),
                    optimizer=optimizer,
                    lr_scheduler=instantiate(config.lr_scheduler, optimizer=optimizer),
                    config=config,
                    device=device,
                    dataloaders=loaders,
                    epoch_len=settings.get("epoch_len"),
                    logger=logger,
                    writer=writer,
                    batch_transforms=transforms,
                    skip_oom=settings.get("skip_oom", False),
                )
                if from_pretrained is not None:
                    load_weights(model, from_pretrained)
                self.checkpoint, self.selection_score = _train(
                    trainer, directory, monitor
                )
            except BaseException:
                try:
                    writer.close()
                except BaseException:
                    logger.exception("Writer cleanup failed after training failed")
                raise
            else:
                writer.close()
        return model

    def _evaluate(self, model: nn.Module) -> dict[str, float]:
        config = self.evaluation
        if config is None:
            config = deepcopy(self.config)
            with open_dict(config):
                config.inferencer = {
                    "device": config.trainer.device,
                    "device_tensors": list(config.trainer.device_tensors),
                }
            available = (split for split in config.datasets if split != "train")
            splits = select_splits(available, self.final_splits)
        else:
            splits = self.final_splits
        return flatten_metrics(evaluate(config, model=model, splits=splits))


def _monitor(value: str) -> tuple[str, str] | None:
    if value == "off":
        return None
    parts = value.split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in {"min", "max"}:
        raise ValueError("trainer.monitor must be 'off' or '<min|max> <metric>'")
    return parts[0], parts[1]


def _restore(trainer: BaseTrainer, path: Path) -> dict[str, Any]:
    trainer.logger.info("Loading checkpoint: %s", path)
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    saved = state["config"]
    current = trainer.config
    if saved["model"] != current.model:
        trainer.logger.warning("Model configuration differs from the checkpoint")
    compatible = (
        saved["optimizer"] == current.optimizer
        and saved["lr_scheduler"] == current.lr_scheduler
    )
    if not compatible:
        trainer.logger.warning(
            "Optimizer or scheduler configuration changed; using fresh state"
        )
    criterion_compatible = saved.get("loss_function") == current.get("loss_function")
    if not criterion_compatible:
        trainer.logger.warning(
            "Loss configuration changed; using fresh criterion state"
        )
    trainer.load_state_dict(
        state, restore_optimizer=compatible, restore_criterion=criterion_compatible
    )
    return state


def _train(
    trainer: BaseTrainer, directory: Path, monitor: tuple[str, str] | None
) -> tuple[Path, float | None]:
    config = trainer.config
    settings = config.trainer
    best_path = directory / "model_best.pth"
    selected: Path | None = None
    best_epoch: int | None = None
    stale = 0
    best = 0.0 if monitor is None else float("inf" if monitor[0] == "min" else "-inf")
    start = 1
    latest: Path | None = None
    if (resume_from := settings.get("resume_from")) is not None:
        latest = directory / resume_from
        state = _restore(trainer, latest)
        start = state["epoch"] + 1
        trainer.logger.info("Resume training from epoch %d", start)
        if (
            monitor is not None
            and _monitor(state["config"]["trainer"].get("monitor", "off")) == monitor
        ):
            best, stale = state["monitor_best"], state.get("not_improved_count", 0)
            best_epoch = state.get("best_epoch")
            if best_epoch is None and "not_improved_count" in state:
                best_epoch = state["epoch"] - stale
            if isfinite(best) and best_epoch == state["epoch"]:
                selected = latest
            elif isfinite(best):
                candidates = [best_path]
                if best_epoch is not None:
                    candidates.append(directory / f"checkpoint-epoch{best_epoch}.pth")
                for path in candidates:
                    if not path.is_file():
                        continue
                    prior = torch.load(path, map_location="cpu", weights_only=False)
                    epoch = prior["epoch"]
                    matches = (
                        epoch < start
                        and (best_epoch is None or epoch == best_epoch)
                        and prior["monitor_best"] == best
                        and _monitor(prior["config"]["trainer"].get("monitor", "off"))
                        == monitor
                    )
                    del prior
                    if matches:
                        selected, best_epoch = path, epoch
                        break
            if isfinite(best) and selected is None:
                trainer.logger.warning(
                    "Previous best weights are unavailable for this resume"
                )
        del state

    patience = settings.get("early_stop", 0)
    for epoch in range(start, settings.n_epochs + 1):
        logs = {**trainer.train_epoch(epoch), **trainer.validate(epoch)}
        trainer.logger.info("Epoch %d: %s", epoch, logs)
        improved = False
        if monitor is not None:
            direction, name = monitor
            score = logs.get(name)
            if score is None:
                trainer.logger.warning("Metric %r missing; disabling selection", name)
                monitor = None
            else:
                improved = isfinite(score) and (
                    score < best if direction == "min" else score > best
                )
                if improved:
                    best, stale, best_epoch = score, 0, epoch
                else:
                    stale += 1
        stop = monitor is not None and patience > 0 and stale >= patience
        save_last = (
            epoch % settings.save_period == 0 or epoch == settings.n_epochs or stop
        )
        if improved or save_last:
            checkpoint = {
                **trainer.state_dict(),
                "epoch": epoch,
                "monitor_best": best,
                "not_improved_count": stale,
                "best_epoch": best_epoch,
                "config": config,
            }
            paths = []
            if improved:
                paths.append(best_path)
                selected = best_path
            if save_last:
                latest = directory / f"checkpoint-epoch{epoch}.pth"
                paths.append(latest)
            for path in paths:
                write_checkpoint(checkpoint, path)
                trainer.logger.info("Saved checkpoint: %s", path)
            if config.writer.log_checkpoints:
                for path in paths:
                    trainer.writer.add_checkpoint(str(path), str(directory.parent))
        if stop:
            break

    if monitor is not None and selected is not None:
        load_weights(trainer.model, selected)
        return selected, best
    assert latest is not None
    return latest, None
