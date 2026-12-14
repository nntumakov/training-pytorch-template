from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.experiments.abstract import BaseExperiment, ExperimentResult

if TYPE_CHECKING:
    from src.experiments.training import TrainExperiment, TrainingResult
    from src.experiments.tuning import OptunaExperiment

__all__ = [
    "BaseExperiment",
    "ExperimentResult",
    "OptunaExperiment",
    "TrainExperiment",
    "TrainingResult",
]

_BACKENDS = {
    "TrainExperiment": "src.experiments.training",
    "TrainingResult": "src.experiments.training",
    "OptunaExperiment": "src.experiments.tuning",
}


def __getattr__(name: str) -> Any:
    """Resolve optional integrations only when a caller requests them."""
    if name not in _BACKENDS:
        raise AttributeError(name)
    value = getattr(import_module(_BACKENDS[name]), name)
    globals()[name] = value
    return value
