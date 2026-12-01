from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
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
from src.trainer import BaseInferencer, BaseTrainer, Trainer
from src.trainer.checkpoint import load_weights, write_checkpoint
from src.utils.init import (
    resume_checkpoint,
    saving_init,
    set_random_seed,
    training_output,
)
from src.utils.io import ROOT_PATH, directory_lock


@dataclass(frozen=True)
class TrainingResult:
    """The fitted model, the checkpoint it represents and its selection score."""

    model: nn.Module
    checkpoint: Path
    selection_score: float | None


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
        trainer_factory: Callable[..., BaseTrainer] | None = None,
        inferencer_factory: Callable[..., BaseInferencer] | None = None,
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.final_splits = tuple(final_splits) if final_splits is not None else None
        self.output_dir = output_dir
        self.writer_factory = writer_factory
        self.log_context = dict(log_context or {})
        self.trainer_factory = trainer_factory
        self.inferencer_factory = inferencer_factory
        self._runtime: _TrainingRun | None = None
        self.checkpoint: Path | None = None
        self.selection_score: float | None = None

    def run(self) -> ExperimentResult[nn.Module]:
        """Keep the writer active through both stages of the experiment."""
        with self._session() as logger, run_stage(logger, "experiment"):
            return super().run()

    def fit(self) -> TrainingResult:
        """Train and select weights without running final evaluation."""
        with self._session() as logger, run_stage(logger, "experiment"):
            model = self._fit()
            assert self.checkpoint is not None
            return TrainingResult(model, self.checkpoint, self.selection_score)

    @contextmanager
    def _session(self) -> Generator[Logger, None, None]:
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
                    or training_output(
                        ROOT_PATH / settings.save_dir, config.writer.run_name
                    )
                ).resolve()
                if ROOT_PATH.resolve().is_relative_to(directory):
                    raise ValueError(
                        f"Training directory cannot contain the project: {directory}"
                    )
                resources.enter_context(directory_lock(directory, blocking=False))
                self.checkpoint = None
                self.selection_score = None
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
                yield logger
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
                trainer_factory = self.trainer_factory
                if trainer_factory is None:
                    recipe = settings.get("factory")
                    trainer_factory = (
                        Trainer
                        if recipe is None
                        else instantiate(recipe, _partial_=True)
                    )
                trainer = trainer_factory(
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
                    config.inferencer = OmegaConf.merge(
                        {
                            "device": config.trainer.device,
                            "device_tensors": list(config.trainer.device_tensors),
                        },
                        config.get("inferencer", {}),
                    )
                available = (split for split in config.datasets if split != "train")
                splits = select_splits(available, splits)
        return flatten_metrics(
            evaluate(
                config,
                model=model,
                splits=splits,
                logger=logger,
                inferencer_factory=self.inferencer_factory,
            )
        )


def _monitor(value: str) -> tuple[str, str] | None:
    if value == "off":
        return None
    parts = value.split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in {"min", "max"}:
        raise ValueError("trainer.monitor must be 'off' or '<min|max> <metric>'")
    return parts[0], parts[1]


def _compatibility_settings(config: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    sections = ("model", "optimizer", "lr_scheduler", "loss_function")
    values = {}
    for key in sections:
        value = config.get(key)
        values[key] = (
            OmegaConf.to_container(value, resolve=True)
            if OmegaConf.is_config(value)
            else value
        )
    values["monitor"] = config["trainer"].get("monitor", "off")
    return values


def _saved_settings(state: dict[str, Any]) -> dict[str, Any]:
    return (
        state["resolved_settings"]
        if "resolved_settings" in state
        else _compatibility_settings(state["config"])
    )


def _owns_checkpoint(trainer: BaseTrainer, state: dict[str, Any]) -> bool:
    current_id = trainer.config.writer.get("run_id")
    saved_id = state["config"].get("writer", {}).get("run_id")
    return current_id is None or saved_id is None or current_id == saved_id


def _restore(
    trainer: BaseTrainer, path: Path, current: dict[str, Any]
) -> dict[str, Any]:
    trainer.logger.info("Loading checkpoint: %s", path)
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    if not _owns_checkpoint(trainer, state):
        raise ValueError("Checkpoint belongs to a different training run")
    saved = _saved_settings(state)
    if saved["model"] != current["model"]:
        trainer.logger.warning("Model configuration differs from the checkpoint")
    compatible = (
        saved["optimizer"] == current["optimizer"]
        and saved["lr_scheduler"] == current["lr_scheduler"]
    )
    if not compatible:
        trainer.logger.warning(
            "Optimizer or scheduler configuration changed; using fresh state"
        )
    criterion_compatible = saved["loss_function"] == current["loss_function"]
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
    resolved_settings = _compatibility_settings(config)
    best_path = directory / "model_best.pth"
    selected: Path | None = None
    best_epoch: int | None = None
    stale = 0
    best = 0.0 if monitor is None else float("inf" if monitor[0] == "min" else "-inf")
    start = 1
    latest: Path | None = None
    history: list[EpochRecord] = []
    if (resume_from := settings.get("resume_from")) is not None:
        latest = resume_checkpoint(directory, resume_from)
        with run_stage(trainer.logger, "checkpoint.restore", checkpoint=str(latest)):
            state = _restore(trainer, latest, resolved_settings)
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
            and _monitor(_saved_settings(state)["monitor"]) == monitor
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
                    if not path.is_file() or not path.resolve().is_relative_to(
                        directory.resolve()
                    ):
                        continue
                    prior = torch.load(path, map_location="cpu", weights_only=False)
                    epoch = prior["epoch"]
                    matches = (
                        _owns_checkpoint(trainer, prior)
                        and epoch < start
                        and (best_epoch is None or epoch == best_epoch)
                        and prior["monitor_best"] == best
                        and _monitor(_saved_settings(prior)["monitor"]) == monitor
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
                "resolved_settings": resolved_settings,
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

    assert latest is not None
    selection_score = None
    if monitor is not None and selected is not None:
        with run_stage(trainer.logger, "weights", source=str(selected)):
            load_weights(trainer.model, selected)
        selection_score = best
    else:
        selected = latest
    if selected != best_path:
        write_checkpoint(selected, best_path)
        if config.writer.log_checkpoints:
            trainer.writer.add_checkpoint(str(best_path), str(directory.parent))
    emit_event(trainer.logger, "checkpoint.selected", checkpoint=selected.name)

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

    return selected, selection_score
