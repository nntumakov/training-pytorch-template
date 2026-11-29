from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from logging import Logger
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn

from src.datasets.utils.core import select_splits
from src.experiments.abstract import BaseExperiment, ExperimentResult
from src.experiments.evaluation import evaluate, flatten_metrics
from src.experiments.plots import log_objective_plot
from src.experiments.training import TrainExperiment
from src.logger import BaseWriter, LocalLogger
from src.logger.events import EventValue, emit_event, run_stage
from src.logger.runtime import run_file, run_logger, writer_session
from src.metrics import Metrics
from src.utils.io import write_json

if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution


@dataclass(frozen=True)
class TrialResult:
    number: int
    params: Mapping[str, int | float | str | bool | None]
    score: float | None
    status: Literal["complete", "failed"]
    checkpoint: Path | None = None
    error: str | None = None


class OptunaExperiment(BaseExperiment[nn.Module]):
    """Select a fitted model on validation, then evaluate it on the final splits."""

    def __init__(
        self,
        training: DictConfig,
        evaluation: DictConfig,
        *,
        space: Mapping[str, Mapping[str, object]],
        metric: str,
        direction: Literal["minimize", "maximize"],
        n_trials: int,
        sampler_seed: int = 0,
        validation_split: str = "val",
        final_splits: tuple[str, ...] | None = None,
        output_dir: Path | None = None,
        study_writer_factory: Callable[[], BaseWriter] = LocalLogger,
    ) -> None:
        self.training = training
        self.evaluation = evaluation
        self.space = space
        self.metric = metric
        self.direction = direction
        self.n_trials = n_trials
        self.sampler_seed = sampler_seed
        self.validation_split = validation_split
        self.final_splits = final_splits
        self.output_dir = output_dir
        self.study_writer_factory = study_writer_factory
        self.trials: list[TrialResult] = []
        self.winner: TrialResult | None = None
        self._runtime: (
            tuple[Path, dict[str, "BaseDistribution"], Logger, BaseWriter | None] | None
        ) = None

    def run(self) -> ExperimentResult[nn.Module]:
        """Keep study diagnostics and final evaluation on the study writer."""
        self.trials.clear()
        self.winner = None
        context: dict[str, EventValue] = {}
        with run_logger("study", context=context) as logger, ExitStack() as resources:
            with run_stage(logger, "setup"):
                distributions = self._validate()
                writer = None
                if self.output_dir is None:
                    directory = Path(
                        resources.enter_context(
                            TemporaryDirectory(prefix="pytorch-study-")
                        )
                    )
                else:
                    directory = self.output_dir.resolve()
                    directory.mkdir(parents=True)
                    resources.enter_context(run_file(logger, directory))
                    writer = self.study_writer_factory()
                    resources.enter_context(writer_session(writer, logger, directory))

            context["study"] = directory.name
            self._runtime = directory, distributions, logger, writer
            try:
                with run_stage(logger, "experiment"):
                    return super().run()
            finally:
                self._runtime = None

    def _fit(self) -> nn.Module:
        assert self._runtime is not None
        directory, distributions, logger, writer = self._runtime
        with run_stage(logger, "study", trials=self.n_trials, direction=self.direction):
            return self._search(directory, distributions, logger, writer)

    def _validate(self) -> dict[str, "BaseDistribution"]:
        if type(self.n_trials) is not int or self.n_trials < 1:
            raise ValueError("n_trials must be a positive integer")
        if self.direction not in {"minimize", "maximize"}:
            raise ValueError(f"Invalid validation direction: {self.direction!r}")
        if self.validation_split in {"test", "train"}:
            raise ValueError(f"Invalid validation split: {self.validation_split!r}")
        if self.training.trainer.get("resume_from") is not None:
            raise ValueError(
                "The tuning recipe must start fresh; disable trainer.resume_from"
            )
        select_splits(self.training.datasets, ("train", self.validation_split))
        final_splits = self.final_splits
        if final_splits is None:
            final_splits = self.evaluation.inferencer.get("splits")
        select_splits(self.evaluation.datasets, final_splits)
        metric_config = self.training.metrics
        metrics: Metrics = instantiate(metric_config)
        names = {metric.name for metric in metrics["inference"]}
        names.update(self.training.writer.loss_names)
        if self.metric not in names:
            raise ValueError(f"Unknown validation metric: {self.metric!r}")

        reserved = {
            "trainer.monitor",
            "trainer.resume_from",
            "trainer.from_pretrained",
            "trainer.seed",
            "trainer.override",
            "trainer.save_dir",
            "writer.run_name",
            "writer.run_id",
            "datasets",
            "metrics",
        }
        missing = object()
        distributions = {}
        for path, options in self.space.items():
            protected = any(
                path == name or path.startswith(f"{name}.") for name in reserved
            )
            if protected or "[" in path or "]" in path or not all(path.split(".")):
                raise ValueError(f"Invalid search path: {path!r}")
            value = OmegaConf.select(self.training, path, default=missing)
            if value is missing or OmegaConf.is_config(value):
                raise ValueError(f"Invalid search path: {path!r}")
            try:
                distributions[path] = _distribution(options)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"Invalid distribution for {path!r}: {error}"
                ) from error
        return distributions

    def _search(
        self,
        directory: Path,
        distributions: dict[str, "BaseDistribution"],
        logger: Logger,
        writer: BaseWriter | None = None,
    ) -> nn.Module:
        try:
            import optuna
        except ImportError as error:
            raise RuntimeError(
                "Install the 'tuning' extra to use OptunaExperiment"
            ) from error

        study = optuna.create_study(
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=self.sampler_seed),
        )
        winner: nn.Module | None = None
        monitor = "min" if self.direction == "minimize" else "max"
        key = f"{self.validation_split}_{self.metric}"
        for _ in range(self.n_trials):
            trial = study.ask(fixed_distributions=distributions)
            experiment = None
            result = None
            candidate_error = None
            try:
                with run_stage(logger, "trial", trial=trial.number) as outcome:
                    if writer is not None:
                        writer.set_step(trial.number, "validation")
                    try:
                        config = deepcopy(self.training)
                        for path, value in trial.params.items():
                            OmegaConf.update(config, path, value, merge=False)
                        with open_dict(config.datasets):
                            for split in list(config.datasets):
                                if split not in {"train", self.validation_split}:
                                    del config.datasets[split]
                        config.trainer.monitor = f"{monitor} {key}"
                        config.writer.run_name = (
                            f"{directory.name}-trial-{trial.number}"
                        )
                        experiment = TrainExperiment(
                            config,
                            output_dir=directory / f"trial-{trial.number}",
                            log_context={
                                "trial": trial.number,
                                "study": directory.name,
                            },
                        )
                        result = experiment.run()
                        score = experiment.selection_score
                        if score is None or not isfinite(score):
                            raise ValueError(
                                f"Missing or non-finite validation score: {key}"
                            )
                    except Exception as error:
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                        candidate_error = error
                        raise
                    study.tell(trial, score)
                    outcome["score"] = score
            except Exception as error:
                if error is not candidate_error:
                    raise
                record = TrialResult(
                    trial.number,
                    trial.params,
                    None,
                    "failed",
                    experiment.checkpoint
                    if self.output_dir is not None and experiment is not None
                    else None,
                    error=f"{type(error).__name__}: {error}",
                )
            else:
                assert result is not None and experiment is not None
                record = TrialResult(
                    trial.number,
                    trial.params,
                    score,
                    "complete",
                    experiment.checkpoint if self.output_dir is not None else None,
                )
                if study.best_trial.number == trial.number:
                    self.winner = record
                    winner = result.model.to("cpu")
            finally:
                del result
            self.trials.append(record)
            if self.output_dir is not None:
                journal = {
                    "best_trial": self.winner.number
                    if self.winner is not None
                    else None,
                    "trials": [_trial_json(trial) for trial in self.trials],
                }
                write_json(journal, directory / "study.json", atomic=True)
                if writer is not None:
                    writer.add_json("study", journal)
                    if record.score is not None:
                        writer.add_scalar(self.metric, record.score)
        if winner is None or self.winner is None:
            raise RuntimeError("No eligible trial produced a fitted model")
        emit_event(
            logger,
            "study.selected",
            trial=self.winner.number,
            score=self.winner.score,
        )
        if writer is not None:
            scores = [
                (trial.number, trial.score)
                for trial in self.trials
                if trial.status == "complete" and trial.score is not None
            ]
            log_objective_plot(
                writer,
                scores,
                metric=key,
                minimize=self.direction == "minimize",
            )
        return winner

    def _evaluate(self, model: nn.Module) -> dict[str, float]:
        assert self._runtime is not None
        _, _, logger, _ = self._runtime
        return flatten_metrics(
            evaluate(
                self.evaluation,
                model=model,
                splits=self.final_splits,
                logger=logger,
            )
        )


def _trial_json(result: TrialResult) -> dict[str, object]:
    record = asdict(result)
    if result.checkpoint is not None:
        record["checkpoint"] = str(result.checkpoint)
    return record


def _distribution(options: Mapping[str, object]) -> "BaseDistribution":
    try:
        from optuna.distributions import (
            CategoricalDistribution,
            FloatDistribution,
            IntDistribution,
        )
    except ImportError as error:
        raise RuntimeError(
            "Install the 'tuning' extra to use OptunaExperiment"
        ) from error

    kind = options["type"]
    keys = set(options)
    if kind == "categorical" and keys == {"type", "choices"}:
        choices = options["choices"]
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
            or any(
                (item is not None and not isinstance(item, (bool, str, int, float)))
                or (isinstance(item, float) and not isfinite(item))
                for item in choices
            )
        ):
            raise ValueError("choices must be a non-empty sequence of finite scalars")
        return CategoricalDistribution(choices)
    if kind in ("int", "float") and {"low", "high"} <= keys <= {
        "type",
        "low",
        "high",
        "log",
    }:
        low, high = options["low"], options["high"]
        log = options.get("log", False)
        if not isinstance(log, bool):
            raise ValueError("log must be a boolean")
        if kind == "int" and type(low) is int and type(high) is int:
            return IntDistribution(low, high, log=log)
        if (
            kind == "float"
            and isinstance(low, (int, float))
            and isinstance(high, (int, float))
        ):
            if (
                not isinstance(low, bool)
                and not isinstance(high, bool)
                and isfinite(low)
                and isfinite(high)
            ):
                return FloatDistribution(low, high, log=log)
        raise ValueError("bounds must be finite numbers matching the distribution type")
    raise ValueError(
        "expected an int, float, or categorical distribution with matching options"
    )
