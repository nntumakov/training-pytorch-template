from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from torch import Tensor

MetricValue = float | Tensor


class BaseMetric(ABC):
    """
    Base class for all metrics
    """

    def __init__(
        self, name: str | None = None, *args: object, **kwargs: object
    ) -> None:
        """
        Args:
            name (str | None): metric name to use in logger and writer.
        """
        self.name = name if name is not None else type(self).__name__

    @abstractmethod
    def __call__(self, *args: Any, **batch: Any) -> MetricValue:
        """
        Defines metric calculation logic for a given batch.
        Can use external functions (like TorchMetrics) or custom ones.
        """
        raise NotImplementedError()


class PartitionMetric(BaseMetric):
    """Accumulate metric state across batches of one partition."""

    @abstractmethod
    def update(self, **batch: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def compute(self) -> MetricValue:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError


Metrics = Mapping[str, Sequence[BaseMetric]]
