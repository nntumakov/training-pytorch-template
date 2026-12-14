from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Union

from torch import Tensor

from src.logger.events import RunEvent

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from pandas import DataFrame
    from PIL.Image import Image

ImageData = Union[str, Path, Tensor, "NDArray", "Image"]


class BaseWriter(ABC):
    """Track step and phase, normalize payloads, and dispatch to a backend."""

    step = 0
    mode = ""
    _step_time: float | None = None

    def set_step(self, step: int, mode: str = "train") -> None:
        """Set the position and report throughput for an advancing step."""
        now = monotonic()
        previous_step, previous_time = self.step, self._step_time
        self.step, self.mode, self._step_time = step, mode, now
        if step > previous_step and previous_time is not None and now > previous_time:
            self.add_scalar(
                "steps_per_sec", (step - previous_step) / (now - previous_time)
            )

    def _object_name(self, name: str) -> str:
        return f"{name}_{self.mode}" if self.mode else name

    def _enabled(self) -> bool:
        return True

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        """Record one metric at the current step."""
        if self._enabled():
            self._write_scalars({self._object_name(scalar_name): scalar})

    def add_scalars(self, scalars: Mapping[str, float]) -> None:
        """Record metrics together, or reuse a custom single-scalar implementation."""
        if not self._enabled() or not scalars:
            return
        if type(self).add_scalar is BaseWriter.add_scalar:
            self._write_scalars(
                {self._object_name(name): value for name, value in scalars.items()}
            )
        else:
            for name, value in scalars.items():
                self.add_scalar(name, value)

    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        """Record a published checkpoint relative to the given base directory."""
        if self._enabled():
            self._write_checkpoint(checkpoint_path, save_dir)

    def bind_output(self, directory: Path) -> None:
        """Allow a local destination to use the experiment's output directory."""

    def add_json(self, name: str, data: object) -> None:
        """Optionally persist a structured artifact under a stable name."""

    def add_event(self, event: RunEvent) -> None:
        """Persist a workflow diagnostic when this destination supports logs."""
        raise NotImplementedError

    def mark_failed(self, *, interrupted: bool) -> None:
        """Allow backends to retain the terminal run status."""

    def add_plot(self, name: str, figure: Figure) -> None:
        """Publish a Matplotlib figure through the writer's image API."""
        if self._enabled():
            with TemporaryDirectory() as directory:
                path = Path(directory) / "plot.png"
                figure.savefig(path, format="png")
                self.add_image(name, path)

    def add_image(self, image_name: str, image: ImageData) -> None:
        """Log a local image path, tensor, array, or PIL image."""
        if self._enabled():
            if isinstance(image, Tensor):
                image = image.detach().cpu()
            elif isinstance(image, Path):
                image = str(image)
            self._write_image(self._object_name(image_name), image)

    def add_images(
        self, image_names: Sequence[str], images: Sequence[ImageData]
    ) -> None:
        """Log a named sequence of images in order."""
        if len(image_names) != len(images):
            raise ValueError("Each image must have one name")
        for name, image in zip(image_names, images, strict=True):
            self.add_image(name, image)

    def add_audio(
        self, audio_name: str, audio: Tensor, sample_rate: int | None = None
    ) -> None:
        """Log audio with its sample axis first after moving it to CPU."""
        if self._enabled():
            self._write_audio(
                self._object_name(audio_name),
                audio.detach().cpu().numpy().T,
                sample_rate,
            )

    def add_text(self, text_name: str, text: str) -> None:
        """Log a named text payload."""
        if self._enabled():
            self._write_text(self._object_name(text_name), text)

    def add_histogram(
        self, hist_name: str, values_for_hist: Tensor, bins: int | str | None = None
    ) -> None:
        """Log a histogram with optional backend-specific binning."""
        if self._enabled():
            self._write_histogram(
                self._object_name(hist_name),
                values_for_hist.detach().cpu().numpy(),
                bins,
            )

    def add_table(self, table_name: str, table: DataFrame) -> None:
        """Log tabular data at the current step."""
        if self._enabled():
            self._write_table(self._object_name(table_name), table)

    def add_pr_curve(self, curve_name: str, curve: object) -> None:
        """Extension point for a backend that supports precision-recall curves."""
        raise NotImplementedError(
            "Precision-recall curves are unavailable for this writer"
        )

    def add_embedding(self, embedding_name: str, embedding: Tensor) -> None:
        """Extension point for a backend that supports embeddings."""
        raise NotImplementedError("Embeddings are unavailable for this writer")

    @abstractmethod
    def close(self) -> None:
        """Finish the run and release its resources."""

    def _write_scalars(self, scalars: Mapping[str, float]) -> None:
        raise NotImplementedError("Implement _write_scalars or add_scalar")

    def _write_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        raise NotImplementedError("Implement _write_checkpoint or add_checkpoint")

    def _write_image(self, name: str, image: ImageData) -> None:
        raise NotImplementedError("Images are unavailable for this writer")

    def _write_audio(
        self, name: str, samples: NDArray, sample_rate: int | None
    ) -> None:
        raise NotImplementedError("Audio is unavailable for this writer")

    def _write_text(self, name: str, text: str) -> None:
        raise NotImplementedError("Text is unavailable for this writer")

    def _write_histogram(
        self, name: str, values: NDArray, bins: int | str | None
    ) -> None:
        raise NotImplementedError("Histograms are unavailable for this writer")

    def _write_table(self, name: str, table: DataFrame) -> None:
        raise NotImplementedError("Tables are unavailable for this writer")
