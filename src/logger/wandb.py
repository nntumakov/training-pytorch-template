from collections.abc import Mapping
from logging import Logger
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run


from src.logger.abstract import BaseWriter, ImageData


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
        self.run: "Run | None" = None
        self.run_id = run_id
        self._exit_code = 0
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
            if self._exit_code:
                self.run.finish(exit_code=self._exit_code)
            else:
                self.run.finish()

    def mark_failed(self, *, interrupted: bool) -> None:
        self._exit_code = 130 if interrupted else 1

    def _enabled(self) -> bool:
        return self.run is not None

    def _write_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        assert self.run is not None
        self.run.save(checkpoint_path, base_path=save_dir)

    def _write_scalars(self, scalars: Mapping[str, float]) -> None:
        assert self.run is not None
        self.run.log(dict(scalars), step=self.step)

    def _write_image(self, name: str, image: ImageData) -> None:
        assert self.run is not None
        self.run.log({name: self.wandb.Image(image)}, step=self.step)

    def _write_audio(
        self, name: str, samples: NDArray, sample_rate: int | None
    ) -> None:
        assert self.run is not None
        self.run.log(
            {name: self.wandb.Audio(samples, sample_rate=sample_rate)}, step=self.step
        )

    def _write_text(self, name: str, text: str) -> None:
        assert self.run is not None
        self.run.log({name: self.wandb.Html(text)}, step=self.step)

    def _write_histogram(
        self, name: str, values: NDArray, bins: int | str | None
    ) -> None:
        assert self.run is not None
        histogram = np.histogram(values, bins=10 if bins is None else bins)
        if histogram[0].shape[0] > 512:
            histogram = np.histogram(values, bins=512)
        self.run.log(
            {name: self.wandb.Histogram(np_histogram=histogram)}, step=self.step
        )

    def _write_table(self, name: str, table: pd.DataFrame) -> None:
        assert self.run is not None
        self.run.log({name: self.wandb.Table(dataframe=table)}, step=self.step)
