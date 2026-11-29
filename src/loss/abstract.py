from abc import ABC, abstractmethod
from typing import Any

from torch import Tensor, nn


class BaseLoss(nn.Module, ABC):
    """Return named losses, including a differentiable scalar loss for training."""

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Tensor]:
        """Compute named tensors. Concrete modules own their input signatures."""
