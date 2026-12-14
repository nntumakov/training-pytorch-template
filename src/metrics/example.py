from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.metrics.abstract import PartitionMetric

if TYPE_CHECKING:
    from torchmetrics import Metric


class ExampleMetric(PartitionMetric):
    def __init__(
        self,
        metric: Metric,
        device: str | torch.device,
        name: str | None = None,
        *args: object,
        **kwargs: object,
    ) -> None:
        """
        Example of a nested metric class. Applies metric function
        object (for example, from TorchMetrics) on tensors.

        Implement update, compute and reset to customize the result reported
        across a partition. The callable supports direct batch evaluation.

        Args:
            metric (Callable): function to calculate metrics.
            device (str): device for the metric calculation (and tensors).
        """
        super().__init__(name, *args, **kwargs)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.metric = metric.to(device)

    def __call__(
        self, logits: torch.Tensor, labels: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        """
        Metric calculation logic.

        Args:
            logits (Tensor): model output predictions.
            labels (Tensor): ground-truth labels.
        Returns:
            metric (float): calculated metric.
        """
        return self.metric(*self._metric_inputs(logits, labels))

    def update(self, **batch: torch.Tensor) -> None:
        self.metric.update(*self._metric_inputs(batch["logits"], batch["labels"]))

    def _metric_inputs(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.metric.device
        return logits.argmax(dim=-1).to(device), labels.to(device)

    def compute(self) -> torch.Tensor:
        return self.metric.compute()

    def reset(self) -> None:
        self.metric.reset()
