from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar

ModelT = TypeVar("ModelT")


@dataclass(frozen=True)
class ExperimentResult(Generic[ModelT]):
    """A fitted object and the final metrics reported for that object."""

    model: ModelT
    metrics: Mapping[str, float]


class BaseExperiment(ABC, Generic[ModelT]):
    """Fit and evaluate a model using procedures chosen by the subclass."""

    def run(self) -> ExperimentResult[ModelT]:
        """Pass the fitted object to evaluation and return it with its metrics."""
        model = self._fit()
        return ExperimentResult(model, self._evaluate(model))

    @abstractmethod
    def _fit(self) -> ModelT:
        """Produce the fitted model for final evaluation."""

    @abstractmethod
    def _evaluate(self, model: ModelT) -> Mapping[str, float]:
        """Evaluate the fitted model."""
