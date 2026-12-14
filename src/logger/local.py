from __future__ import annotations

import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from torch import Tensor

from src.logger.abstract import BaseWriter, ImageData
from src.logger.events import RunEvent
from src.utils.io import write_json

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from pandas import DataFrame


@contextmanager
def _publish_file(path: Path) -> Generator[Path]:
    with NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class LocalLogger(BaseWriter):
    """Persist a run's metrics and artifacts under its output directory."""

    def __init__(
        self,
        logger: object = None,
        project_config: object = None,
        *,
        directory: str | Path | None = None,
        **options: object,
    ) -> None:
        self.directory = Path(directory).resolve() if directory is not None else None

    def bind_output(self, directory: Path) -> None:
        """Use the experiment directory unless a separate root was configured."""
        if self.directory is None:
            self.directory = directory.resolve()

    def _path(self, name: str, extension: str) -> Path:
        if self.directory is None:
            raise ValueError("LocalLogger needs an output directory")
        path = (self.directory / (name + extension)).resolve()
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.is_relative_to(self.directory)
        ):
            raise ValueError(
                f"Artifact name must stay inside the run directory: {name!r}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _media(self, name: str, extension: str) -> Path:
        return self._path(f"media/{self.step}/{name}", extension)

    def _write_scalars(self, scalars: Mapping[str, float]) -> None:
        values = {
            name: float(value) if isfinite(value) else None
            for name, value in scalars.items()
        }
        event = {"step": self.step, "phase": self.mode, "scalars": values}
        with self._path("metrics", ".jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    def add_event(self, event: RunEvent) -> None:
        with self._path("events", ".jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def add_json(self, name: str, data: object) -> None:
        write_json(data, self._path(name, ".json"), atomic=True)

    def add_plot(self, name: str, figure: Figure) -> None:
        with _publish_file(self._path(name, ".png")) as temporary:
            figure.savefig(temporary, format="png")

    def _write_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        source = Path(checkpoint_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if self.directory is not None and source.is_relative_to(self.directory):
            return
        relative = source.relative_to(Path(save_dir).resolve())
        with _publish_file(
            self._path(f"checkpoints/{relative.as_posix()}", "")
        ) as temporary:
            copyfile(source, temporary)

    def _write_image(self, name: str, image: ImageData) -> None:
        from PIL import Image
        from torchvision.transforms.functional import to_pil_image

        with _publish_file(self._media(name, ".png")) as destination:
            if isinstance(image, (str, Path)):
                with Image.open(image) as opened:
                    opened.save(destination)
            elif isinstance(image, Image.Image):
                image.save(destination)
            else:
                to_pil_image(image).save(destination)

    def _write_audio(
        self, name: str, samples: NDArray, sample_rate: int | None
    ) -> None:
        from src.logger.utils import write_wav

        with _publish_file(self._media(name, ".wav")) as temporary:
            write_wav(temporary, samples, sample_rate)

    def _write_text(self, name: str, text: str) -> None:
        with _publish_file(self._media(name, ".txt")) as temporary:
            temporary.write_text(text, encoding="utf-8")

    def _write_histogram(
        self, name: str, values: NDArray, bins: int | str | None
    ) -> None:
        import numpy as np

        counts, edges = np.histogram(
            values[np.isfinite(values)], bins=10 if bins is None else bins
        )
        write_json(
            {"counts": counts.tolist(), "edges": edges.tolist()},
            self._media(name, ".json"),
            atomic=True,
        )

    def _write_table(self, name: str, table: DataFrame) -> None:
        with _publish_file(self._media(name, ".csv")) as temporary:
            table.to_csv(temporary, index=False)

    def add_embedding(self, embedding_name: str, embedding: Tensor) -> None:
        import numpy as np

        with _publish_file(
            self._media(self._object_name(embedding_name), ".npy")
        ) as temporary:
            np.save(temporary, embedding.detach().cpu().numpy())

    def add_pr_curve(self, curve_name: str, curve: object) -> None:
        write_json(
            curve, self._media(self._object_name(curve_name), ".json"), atomic=True
        )

    def close(self) -> None:
        """Finish the local run. Each event closes its own file."""
