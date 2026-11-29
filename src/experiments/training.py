from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from logging import Logger
from math import isfinite
from pathlib import Path
from typing import Any, cast

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.optim import Optimizer

from src.datasets.utils.core import get_dataloaders, select_splits
from src.experiments.abstract import BaseExperiment, ExperimentResult
from src.experiments.evaluation import evaluate, flatten_metrics, resolve_device
from src.experiments.plots import EpochRecord, log_training_plots
from src.logger import BaseWriter
from src.logger.composed import WriterFactory
from src.logger.events import EventValue, emit_event, run_stage
from src.logger.runtime import run_file, run_logger, writer_session
from src.trainer import BaseTrainer, Trainer
from src.trainer.checkpoint import load_weights, write_checkpoint
from src.utils.init import saving_init, set_random_seed
from src.utils.io import ROOT_PATH


@dataclass(frozen=True)
class _TrainingRun:
    config: DictConfig
    directory: Path
    logger: Logger
    writer: BaseWriter
    monitor: tuple[str, str] | None


class TrainExperiment(BaseExperiment[nn.Module]):
    """Train one recipe and evaluate the selected weights."""

    def __init__(
        self,
        config: DictConfig,
        *,
        evaluation: DictConfig | None = None,
        final_splits: Sequence[str] | None = None,
        output_dir: Path | None = None,
        writer_factory: WriterFactory | None = None,
        log_context: Mapping[str, EventValue] | None = None,
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.final_splits = tuple(final_splits) if final_splits is not None else None
        self.output_dir = output_dir
        self.writer_factory = writer_factory
        self.log_context = dict(log_context or {})
        self._runtime: _TrainingRun | None = None
        self.checkpoint: Path | None = None
        self.selection_score: float | None = None

    def run(self) -> ExperimentResult[nn.Module]:
        """Keep the writer active through both stages of the experiment."""
        self.checkpoint = None
        self.selection_score = None
        config = deepcopy(self.config)
        context = dict(self.log_context)
        with run_logger("train", context=context) as logger, ExitStack() as resources:
            with run_stage(logger, "setup"):
                settings = config.trainer
                from_pretrained = settings.get("from_pretrained")
                if (
                    settings.get("resume_from") is not None
                    and from_pretrained is not None
                ):
                    raise ValueError("Use either resume_from or from_pretrained")
                if settings.n_epochs < 1 or settings.save_period < 1:
                    raise ValueError("n_epochs and save_period must be positive")
                if settings.get("epoch_len") is not None and settings.epoch_len < 1:
                    raise ValueError("epoch_len must be positive or null")
                monitor = _monitor(settings.get("monitor", "off"))
                context["run"] = config.writer.run_name
                directory = (
                    self.output_dir
                    or ROOT_PATH / settings.save_dir / config.writer.run_name
                ).resolve()
                saving_init(directory, config)
                context["run_id"] = config.writer.run_id
                resources.enter_context(run_file(logger, directory))
                resolved = OmegaConf.to_container(config, resolve=True)
                assert isinstance(resolved, dict)
                writer: BaseWriter
                if self.writer_factory is None:
                    writer = instantiate(config.writer, logger, resolved)
                else:
                    writer = self.writer_factory(logger, cast(dict[str, Any], resolved))
                resources.enter_context(writer_session(writer, logger, directory))

            self._runtime = _TrainingRun(config, directory, logger, writer, monitor)
            try:
                with run_stage(logger, "experiment"):
                    return super().run()
            finally:
                self._runtime = None

    def _fit(self) -> nn.Module:
        runtime = self._runtime
        assert runtime is not None
        config, logger, writer = runtime.config, runtime.logger, runtime.writer
        settings = config.trainer
        with run_stage(logger, "fit", device=settings.device) as fit:
            device = resolve_device(settings.device)
            fit["device"] = device
            set_random_seed(settings.seed)
            loaders, transforms = get_dataloaders(config, device, logger=logger)
            with run_stage(logger, "model", device=device) as model_stage:
                model: nn.Module = instantiate(config.model)
                model.to(device)
                model_stage["model"] = type(model).__name__
                criterion: nn.Module = instantiate(config.loss_function)
                criterion.to(device)
                optimizer: Optimizer = instantiate(
                    config.optimizer,
                    params=(p for p in model.parameters() if p.requires_grad),
                )
                logger.debug("%s", model)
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
            if (from_pretrained := settings.get("from_pretrained")) is not None:
                with run_stage(logger, "weights", source=str(from_pretrained)):
                    load_weights(model, from_pretrained)
            self.checkpoint, self.selection_score = _train(
                trainer, runtime.directory, runtime.monitor
            )
            return model

    def _evaluate(self, model: nn.Module) -> dict[str, float]:
        assert self._runtime is not None
        logger = self._runtime.logger
        config = self.evaluation
        splits = self.final_splits
        if config is None:
            with run_stage(logger, "evaluation.prepare"):
                config = deepcopy(self.config)
                with open_dict(config):
                    config.inferencer = {
                        "device": config.trainer.device,
                        "device_tensors": list(config.trainer.device_tensors),
                    }
                available = (split for split in config.datasets if split != "train")
                splits = select_splits(available, splits)
        return flatten_metrics(
            evaluate(config, model=model, splits=splits, logger=logger)
        )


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
    history: list[EpochRecord] = []
    if (resume_from := settings.get("resume_from")) is not None:
        latest = directory / resume_from
        with run_stage(trainer.logger, "checkpoint.restore", checkpoint=str(latest)):
            state = _restore(trainer, latest)
        start = state["epoch"] + 1
        history = [
            record
            for record in state.get("epoch_history", ())
            if record["epoch"] < start
        ]
        emit_event(
            trainer.logger,
            "fit.resumed",
            start_epoch=start,
            checkpoint=str(latest),
        )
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
        training = trainer.train_epoch(epoch)
        validation = trainer.validate(epoch)
        logs = {**training, **validation}
        history.append(
            {
                "epoch": epoch,
                "training": {
                    name: value for name, value in training.items() if isfinite(value)
                },
                "validation": {
                    name: value for name, value in validation.items() if isfinite(value)
                },
                "learning_rates": [
                    float(group["lr"]) for group in trainer.optimizer.param_groups
                ],
            }
        )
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
                "epoch_history": history,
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
                with run_stage(
                    trainer.logger,
                    "checkpoint.write",
                    epoch=epoch,
                    checkpoint=path.name,
                ):
                    write_checkpoint(checkpoint, path)
                emit_event(
                    trainer.logger,
                    "checkpoint.saved",
                    epoch=epoch,
                    checkpoint=path.name,
                )
            if config.writer.log_checkpoints:
                for path in paths:
                    trainer.writer.add_checkpoint(str(path), str(directory.parent))
        if stop:
            emit_event(trainer.logger, "fit.early_stop", epoch=epoch, patience=patience)
            break

    if history:
        add_json = getattr(trainer.writer, "add_json", None)
        if add_json is not None:
            add_json("plots/history", history)
        if hasattr(trainer.writer, "add_plot"):
            log_training_plots(
                trainer.writer,
                history,
                loss_names=config.writer.loss_names,
                validation_splits=tuple(trainer.evaluation_dataloaders),
            )

    if monitor is not None and selected is not None:
        with run_stage(trainer.logger, "weights", source=str(selected)):
            load_weights(trainer.model, selected)
        emit_event(
            trainer.logger,
            "checkpoint.selected",
            checkpoint=selected.name,
        )
        return selected, best
    assert latest is not None
    emit_event(trainer.logger, "checkpoint.selected", checkpoint=latest.name)
    return latest, None
