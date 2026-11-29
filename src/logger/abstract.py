from abc import ABC, abstractmethod
from collections.abc import Mapping


class BaseWriter(ABC):
    """Write experiment metrics and artifacts for one acquired run."""

    @abstractmethod
    def set_step(self, step: int, mode: str = "train") -> None:
        """Set the step and partition for subsequent writes."""

    @abstractmethod
    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        """Record one metric at the current step."""

    @abstractmethod
    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        """Record a published checkpoint relative to the given base directory."""

    @abstractmethod
    def close(self) -> None:
        """Finish the run and release its resources."""

    def add_scalars(self, scalars: Mapping[str, float]) -> None:
        """Record each named scalar at the current step."""
        for name, value in scalars.items():
            self.add_scalar(name, value)
