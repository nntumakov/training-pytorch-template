import hashlib
import json
import os
from collections.abc import Mapping
from logging import Logger, getLogger
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import time_ns
from typing import Any
from uuid import uuid4

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pandas import DataFrame
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import to_pil_image

from src.logger.abstract import BaseWriter, ImageData
from src.logger.events import RunEvent
from src.logger.utils import write_wav
from src.utils.io import read_json, write_json


class MLflowLogger(BaseWriter):
    """Publish metrics and artifacts using an explicit MLflow client and run."""

    def __init__(
        self,
        logger: Logger | None = None,
        project_config: dict[str, Any] | None = None,
        *,
        tracking_uri: str | None = None,
        artifact_location: str | None = None,
        experiment_name: str = "pytorch_template",
        run_name: str | None = None,
        run_id: str | None = None,
        directory: str | Path | None = None,
        **options: object,
    ) -> None:
        try:
            from mlflow.tracking import MlflowClient
        except ImportError as error:
            raise ImportError(
                "Install the 'mlflow' extra to use MLflowLogger"
            ) from error

        uri = (
            tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or f"sqlite:///{Path.cwd() / 'mlflow.db'}"
        )
        self.client: MlflowClient = MlflowClient(tracking_uri=uri)
        self._logger = logger or getLogger(__name__)
        self._destination = hashlib.sha256(uri.encode()).hexdigest()
        self.experiment_name = experiment_name
        self.artifact_location = artifact_location
        self.run_name = run_name
        self.template_run_id = run_id
        config = project_config or {}
        self._inference = config.get("_template_workflow") == "inference" or (
            "inferencer" in config and "trainer" not in config
        )
        self._resume = (
            not self._inference
            and config.get("trainer", {}).get("resume_from") is not None
        )
        self.tracking_run_id: str | None = None
        self._status = "FINISHED"
        self._closed = False
        self._event_prefix = uuid4().hex
        self._events = 0
        if directory is not None:
            self.bind_output(Path(directory))

    def bind_output(self, directory: Path) -> None:
        if self.tracking_run_id is not None:
            return

        from mlflow.exceptions import MlflowException

        directory.mkdir(parents=True, exist_ok=True)
        namespace = "mlflow-inference" if self._inference else "mlflow"
        association = directory / f"{namespace}-run.json"
        scoped_key = hashlib.sha256(
            f"{self._destination}:{self.experiment_name}".encode()
        ).hexdigest()
        scoped = directory / f"{namespace}-runs" / f"{scoped_key}.json"
        saved = read_json(association) if association.is_file() else None
        if saved is not None and (
            saved["destination"] != self._destination
            or saved["experiment"] != self.experiment_name
        ):
            association = scoped
            saved = read_json(scoped) if scoped.is_file() else None
            if self._resume and saved is None:
                raise ValueError(
                    "MLflow resume requires the original tracking destination and experiment"
                )
        elif saved is None and scoped.is_file():
            association = scoped
            saved = read_json(scoped)
        if self._resume and saved is not None:
            run_id = saved["run_id"]
            if self.template_run_id is not None:
                saved_run = self.client.get_run(run_id)
                if saved_run.data.tags.get("template.run_id") != self.template_run_id:
                    raise ValueError(
                        "MLflow association belongs to a different template run"
                    )
            self.client.update_run(run_id, status="RUNNING")
            self.tracking_run_id = run_id
            return

        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            try:
                experiment_id = self.client.create_experiment(
                    self.experiment_name, artifact_location=self.artifact_location
                )
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                experiment = self.client.get_experiment_by_name(self.experiment_name)
                if experiment is None:
                    raise
                experiment_id = experiment.experiment_id
        else:
            experiment_id = experiment.experiment_id

        tags = {"template.run_id": self.template_run_id} if self.template_run_id else {}
        run = self.client.create_run(experiment_id, run_name=self.run_name, tags=tags)
        self.tracking_run_id = run.info.run_id
        try:
            association.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                {
                    "destination": self._destination,
                    "experiment": self.experiment_name,
                    "run_id": self.tracking_run_id,
                },
                association,
                atomic=True,
            )
        except BaseException as error:
            self.mark_failed(interrupted=isinstance(error, KeyboardInterrupt))
            try:
                self.close()
            except BaseException:
                self._logger.exception("MLflow cleanup failed during setup")
            raise

    def _run(self) -> str:
        if self.tracking_run_id is None or self._closed:
            raise RuntimeError(
                "MLflowLogger needs an active run. Call bind_output first."
            )
        return self.tracking_run_id

    def _write_scalars(self, scalars: Mapping[str, float]) -> None:
        from mlflow.entities import Metric

        timestamp = time_ns() // 1_000_000
        metrics = [
            Metric(name, value, timestamp, self.step) for name, value in scalars.items()
        ]
        self.client.log_batch(self._run(), metrics=metrics)

    def _write_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        source = Path(checkpoint_path).resolve()
        relative = source.relative_to(Path(save_dir).resolve())
        folder = PurePosixPath("checkpoints", *relative.parent.parts)
        self.client.log_artifact(
            self._run(), str(source), artifact_path=folder.as_posix()
        )

    def add_event(self, event: RunEvent) -> None:
        self._events += 1
        self.add_json(f"events/{self._event_prefix}/{self._events:06d}", event)

    def add_json(self, name: str, data: object) -> None:
        self.client.log_text(
            self._run(), json.dumps(data, ensure_ascii=False, indent=2), f"{name}.json"
        )

    def add_plot(self, name: str, figure: Figure) -> None:
        self.client.log_figure(self._run(), figure, f"{name}.png")

    def _media(self, name: str, extension: str) -> str:
        return f"media/{self.step}/{name}.{extension}"

    def _write_image(self, name: str, image: ImageData) -> None:
        destination = self._media(name, "png")
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                self.client.log_image(self._run(), opened, artifact_file=destination)
        else:
            prepared = to_pil_image(image) if isinstance(image, Tensor) else image
            self.client.log_image(self._run(), prepared, artifact_file=destination)

    def _write_audio(
        self, name: str, samples: NDArray, sample_rate: int | None
    ) -> None:
        with TemporaryDirectory() as directory:
            artifact = PurePosixPath(self._media(name, "wav"))
            path = Path(directory) / artifact.name
            write_wav(path, samples, sample_rate)
            self.client.log_artifact(
                self._run(), str(path), artifact_path=artifact.parent.as_posix()
            )

    def _write_histogram(
        self, name: str, values: NDArray, bins: int | str | None
    ) -> None:
        counts, edges = np.histogram(
            values[np.isfinite(values)], bins=10 if bins is None else bins
        )
        self.client.log_dict(
            self._run(),
            {"counts": counts.tolist(), "edges": edges.tolist()},
            self._media(name, "json"),
        )

    def _write_text(self, name: str, text: str) -> None:
        self.client.log_text(self._run(), text, self._media(name, "txt"))

    def _write_table(self, name: str, table: DataFrame) -> None:
        self.client.log_text(
            self._run(), table.to_csv(index=False), self._media(name, "csv")
        )

    def add_embedding(self, embedding_name: str, embedding: Tensor) -> None:
        with TemporaryDirectory() as directory:
            name = PurePosixPath(self._media(self._object_name(embedding_name), "npy"))
            path = Path(directory) / name.name
            np.save(path, embedding.detach().cpu().numpy())
            self.client.log_artifact(
                self._run(), str(path), artifact_path=name.parent.as_posix()
            )

    def add_pr_curve(self, curve_name: str, curve: object) -> None:
        self.add_json(f"media/{self.step}/{self._object_name(curve_name)}", curve)

    def mark_failed(self, *, interrupted: bool) -> None:
        self._status = "KILLED" if interrupted else "FAILED"

    def close(self) -> None:
        if not self._closed and self.tracking_run_id is not None:
            self.client.set_terminated(self.tracking_run_id, status=self._status)
            self._closed = True
