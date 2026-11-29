from collections.abc import Mapping, Sequence
from datetime import datetime
from logging import Logger
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL.Image import Image
from torch import Tensor

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run


from src.logger.abstract import BaseWriter


class WandBWriter(BaseWriter):
    """
    Class for experiment tracking via WandB.

    See https://docs.wandb.ai/.
    """

    def __init__(
        self,
        logger: Logger,
        project_config: dict[str, Any],
        project_name: str,
        entity: str | None = None,
        run_id: str | None = None,
        run_name: str | None = None,
        mode: Literal["online", "offline", "disabled", "shared"] = "online",
        **kwargs: Any,
    ) -> None:
        """
        API key is expected to be provided by the user in the terminal.

        Args:
            logger (Logger): logger that logs output.
            project_config (dict): config for the current experiment.
            project_name (str): name of the project inside experiment tracker.
            entity (str | None): name of the entity inside experiment
                tracker. Used if you work in a team.
            run_id (str | None): the id of the current run.
            run_name (str | None): the name of the run. If None, random name
                is given.
            mode (str): if online, log data to the remote server. If
                offline, log locally.
        """
        self.step = 0
        self.mode = ""
        self.timer = datetime.now()
        self.run: "Run | None" = None
        self.run_id = run_id
        if mode == "disabled":
            return

        try:
            import wandb

            if mode in ("online", "shared"):
                wandb.login()

            self.run = wandb.init(
                project=project_name,
                entity=entity,
                config=project_config,
                name=run_name,
                reinit="create_new",
                resume="allow",
                id=self.run_id,
                mode=mode,
                save_code=kwargs.get("save_code", False),
            )
            self.wandb = wandb

        except ImportError:
            logger.warning("For use wandb install it via \n\t pip install wandb")

    def close(self) -> None:
        if self.run is not None:
            self.run.finish()

    def set_step(self, step: int, mode: str = "train") -> None:
        """
        Define current step and mode for the tracker.

        Calculates the difference between method calls to monitor
        training/evaluation speed.

        Args:
            step (int): current step.
            mode (str): current mode (partition name).
        """
        if self.run is None:
            return
        self.mode = mode
        previous_step = self.step
        self.step = step
        if step == 0:
            self.timer = datetime.now()
        else:
            duration = datetime.now() - self.timer
            self.add_scalar(
                "steps_per_sec", (self.step - previous_step) / duration.total_seconds()
            )
            self.timer = datetime.now()

    def _object_name(self, object_name: str) -> str:
        """
        Update object_name (scalar, image, etc.) with the
        current mode (partition name). Used to separate metrics
        from different partitions.

        Args:
            object_name (str): current object name.
        Returns:
            object_name (str): updated object name.
        """
        return f"{object_name}_{self.mode}"

    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        """
        Log checkpoints to the experiment tracker.

        The checkpoints will be available in the files section
        inside the run_name dir.

        Args:
            checkpoint_path (str): path to the checkpoint file.
            save_dir (str): path to the dir, where checkpoint is saved.
        """
        if self.run is None:
            return
        self.run.save(checkpoint_path, base_path=save_dir)

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        """
        Log a scalar to the experiment tracker.

        Args:
            scalar_name (str): name of the scalar to use in the tracker.
            scalar (float): value of the scalar.
        """
        if self.run is None:
            return
        self.run.log(
            {
                self._object_name(scalar_name): scalar,
            },
            step=self.step,
        )

    def add_scalars(self, scalars: Mapping[str, float]) -> None:
        """
        Log several scalars to the experiment tracker.

        Args:
            scalars (dict): dict, containing scalar name and value.
        """
        if self.run is None:
            return
        self.run.log(
            {
                self._object_name(scalar_name): scalar
                for scalar_name, scalar in scalars.items()
            },
            step=self.step,
        )

    def add_image(
        self, image_name: str, image: str | Path | Tensor | NDArray | Image
    ) -> None:
        """
        Log an image to the experiment tracker.

        Args:
            image_name (str): name of the image to use in the tracker.
            image (Path | ndarray | Image): image in the WandB-friendly
                format.
        """
        if self.run is None:
            return
        self.run.log(
            {self._object_name(image_name): self.wandb.Image(image)}, step=self.step
        )

    def add_audio(
        self, audio_name: str, audio: Tensor, sample_rate: int | None = None
    ) -> None:
        """
        Log an audio to the experiment tracker.

        Args:
            audio_name (str): name of the audio to use in the tracker.
            audio (Path | ndarray): audio in the WandB-friendly format.
            sample_rate (int): audio sample rate.
        """
        if self.run is None:
            return
        samples = audio.detach().cpu().numpy().T
        self.run.log(
            {
                self._object_name(audio_name): self.wandb.Audio(
                    samples, sample_rate=sample_rate
                )
            },
            step=self.step,
        )

    def add_text(self, text_name: str, text: str) -> None:
        """
        Log text to the experiment tracker.

        Args:
            text_name (str): name of the text to use in the tracker.
            text (str): text content.
        """
        if self.run is None:
            return
        self.run.log(
            {self._object_name(text_name): self.wandb.Html(text)}, step=self.step
        )

    def add_histogram(
        self, hist_name: str, values_for_hist: Tensor, bins: int | str | None = None
    ) -> None:
        """
        Log histogram to the experiment tracker.

        Args:
            hist_name (str): name of the histogram to use in the tracker.
            values_for_hist (Tensor): array of values to calculate
                histogram of.
            bins (int | str): the definition of bins for the histogram.
        """
        if self.run is None:
            return
        values = values_for_hist.detach().cpu().numpy()
        np_hist = np.histogram(values, bins=10 if bins is None else bins)
        if np_hist[0].shape[0] > 512:
            np_hist = np.histogram(values, bins=512)

        hist = self.wandb.Histogram(np_histogram=np_hist)

        self.run.log({self._object_name(hist_name): hist}, step=self.step)

    def add_table(self, table_name: str, table: pd.DataFrame) -> None:
        """
        Log table to the experiment tracker.

        Args:
            table_name (str): name of the table to use in the tracker.
            table (DataFrame): table content.
        """
        if self.run is None:
            return
        self.run.log(
            {self._object_name(table_name): self.wandb.Table(dataframe=table)},
            step=self.step,
        )

    def add_images(
        self, image_names: Sequence[str], images: Sequence[Tensor]
    ) -> NoReturn:
        raise NotImplementedError()

    def add_pr_curve(self, curve_name: str, curve: object) -> NoReturn:
        raise NotImplementedError()

    def add_embedding(self, embedding_name: str, embedding: Tensor) -> NoReturn:
        raise NotImplementedError()
