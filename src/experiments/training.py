from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any, cast

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.optim import Optimizer

from src.datasets.utils.core import get_dataloaders, select_splits
from src.experiments.abstract import BaseExperiment, ExperimentResult
from src.experiments.evaluation import evaluate, flatten_metrics, resolve_device
from src.experiments.plots import log_training_plots
from src.logger import BaseWriter
from src.logger.composed import WriterFactory
from src.logger.events import EventValue, run_stage
from src.logger.runtime import run_file, run_logger, writer_session
from src.trainer import BaseInferencer, BaseTrainer, Trainer
from src.trainer.checkpoint import load_weights
from src.trainer.epochs import _monitor, compatibility_settings, run_epochs
from src.utils.init import (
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


def _train(
    trainer: BaseTrainer, directory: Path, monitor: tuple[str, str] | None
) -> tuple[Path, float | None]:
    settings = compatibility_settings(trainer.config)
    for key, value in settings.items():
        if OmegaConf.is_config(value):
            settings[key] = OmegaConf.to_container(value, resolve=True)
    result = run_epochs(trainer, directory, monitor, settings)
    if result.history and hasattr(trainer.writer, "add_plot"):
        log_training_plots(
            trainer.writer,
            result.history,
            loss_names=trainer.config["writer"]["loss_names"],
            validation_splits=tuple(trainer.evaluation_dataloaders),
        )
    return result.checkpoint, result.selection_score
