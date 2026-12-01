from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from torch import Tensor

from src.metrics import BaseMetric, MetricValue, PartitionMetric
from src.metrics.tracker.abstract import BaseMetricTracker

if TYPE_CHECKING:
    from src.logger import BaseWriter


class MetricTracker(BaseMetricTracker):
    """Aggregate weighted scalars, batch observations, and partition metrics."""

    def __init__(
        self,
        *keys: str,
        writer: "BaseWriter | None" = None,
        metrics: Sequence[BaseMetric] = (),
    ) -> None:
        """Register scalar slots and metric instances. The writer is kept for compatibility."""
        self.writer = writer
        self._metrics = tuple(metrics)
        self._names = (*keys, *(metric.name for metric in self._metrics))
        if len(self._names) != len(set(self._names)):
            raise ValueError(f"Duplicate metric names: {self._names}")
        self._partition_metrics = {
            metric.name: metric
            for metric in self._metrics
            if isinstance(metric, PartitionMetric)
        }
        self._scalars = dict.fromkeys(
            (key for key in self._names if key not in self._partition_metrics), (0.0, 0)
        )
        self._updated: set[str] = set()
        self.reset()

    def reset(self) -> None:
        for key in self._scalars:
            self._scalars[key] = (0.0, 0)
        self._updated.clear()
        for metric in self._partition_metrics.values():
            metric.reset()

    def update_batch(self, batch: Mapping[str, Tensor]) -> None:
        for metric in self._metrics:
            if isinstance(metric, PartitionMetric):
                metric.update(**batch)
                self._updated.add(metric.name)
            else:
                self.update(metric.name, metric(**batch))

    def update(self, key: str, value: MetricValue, n: int = 1) -> None:
        if key in self._partition_metrics:
            raise ValueError(f"Partition metric {key!r} requires a batch update")
        total, count = self._scalars[key]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("Weight must be a positive integer")
        scalar = _scalar(value)
        self._scalars[key] = (total + scalar * n, count + n)

    def avg(self, key: str) -> float:
        if key in self._partition_metrics:
            return (
                _scalar(self._partition_metrics[key].compute())
                if key in self._updated
                else 0.0
            )
        total, count = self._scalars[key]
        return total / count if count else 0.0

    def keys(self) -> tuple[str, ...]:
        return self._names


def _scalar(value: MetricValue) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError("A metric tensor must contain exactly one element")
        return float(value.item())
    return float(value)
