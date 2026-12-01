from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from torch import Tensor

from src.metrics import MetricValue


class BaseMetricTracker(ABC):
    """Aggregate and read metric values for one training or evaluation partition."""

    @abstractmethod
    def reset(self) -> None:
        """Clear observations while preserving registrations."""

    @abstractmethod
    def update(self, key: str, value: MetricValue, n: int = 1) -> None:
        """Record a scalar observation with a positive integer weight."""

    @abstractmethod
    def update_batch(self, batch: Mapping[str, Tensor]) -> None:
        """Observe a batch using the configured metrics."""

    @abstractmethod
    def avg(self, key: str) -> float:
        """Read the scalar result for a registered metric."""

    @abstractmethod
    def keys(self) -> Sequence[str]:
        """Return registered names in order."""

    def result(self) -> dict[str, float]:
        """Return an independent snapshot of current results."""
        return {key: self.avg(key) for key in self.keys()}
