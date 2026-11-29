from collections.abc import Mapping
from pathlib import Path

from hydra import compose
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from src.experiments.abstract import BaseExperiment
from src.experiments.tuning import OptunaExperiment
from src.logger import LocalLogger
from src.utils.io import ROOT_PATH


def configured_experiment(config: DictConfig) -> BaseExperiment[object]:
    """Construct a configured experiment without instantiating its input recipes."""
    recipe = config.get("experiment")
    if not isinstance(recipe, DictConfig) or "_target_" not in recipe:
        raise ValueError("Set experiment._target_ to a BaseExperiment class or factory")
    experiment = instantiate(
        recipe, config, _recursive_=False, _convert_="none", _partial_=False
    )
    if not isinstance(experiment, BaseExperiment):
        raise TypeError("experiment._target_ must return a BaseExperiment")
    return experiment


def create_study_experiment(config: DictConfig) -> BaseExperiment[nn.Module]:
    """Use the tuning recipe to compose and configure a study and its trials."""
    return OptunaExperiment(
        compose(config.base_config, list(config.base_overrides)),
        compose(config.evaluation_config, list(config.evaluation_overrides)),
        space=config.space,
        metric=config.metric,
        direction=config.direction,
        n_trials=config.n_trials,
        sampler_seed=config.sampler_seed,
        validation_split=config.validation_split,
        final_splits=tuple(config.final_splits)
        if config.final_splits is not None
        else None,
        study_writer_factory=instantiate(config.study_writer)
        if config.get("study_writer") is not None
        else LocalLogger,
        output_dir=ROOT_PATH / Path(config.output_dir)
        if config.output_dir is not None
        else None,
    )


def print_metrics(metrics: Mapping[str, float]) -> None:
    """Print machine-readable metric lines to stdout."""
    for name, value in metrics.items():
        print(f"{name}: {value}")
