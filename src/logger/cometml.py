from collections.abc import Mapping
from logging import Logger
from typing import Any

import pandas as pd
from numpy.typing import NDArray

from src.logger.abstract import BaseWriter, ImageData


class CometMLWriter(BaseWriter):
    """
    Class for experiment tracking via CometML.

    See https://www.comet.com/docs/v2/.
    """

    def __init__(
        self,
        logger: Logger,
        project_config: dict[str, Any],
        project_name: str,
        workspace: str | None = None,
        run_id: str | None = None,
        run_name: str | None = None,
        mode: str = "online",
        **kwargs: Any,
    ) -> None:
        """
        Online mode authenticates through the SDK. Offline mode creates a local run.

        Args:
            logger (Logger): logger that logs output.
            project_config (dict): config for the current experiment.
            project_name (str): name of the project inside experiment tracker.
            workspace (str | None): name of the workspace inside experiment
                tracker. Used if you work in a team.
            run_id (str | None): the id of the current run.
            run_name (str | None): the name of the run. If None, random name
                is given.
            mode (str): if online, log data to the remote server. If
                offline, log locally.
        """
        try:
            import comet_ml
        except ImportError as error:
            raise ImportError("Install comet-ml to use CometMLWriter") from error

        offline = mode == "offline"
        if not offline:
            comet_ml.login()

        self.run_id = run_id
        capture = {
            key: kwargs.get(key, False)
            for key in (
                "log_code",
                "log_graph",
                "auto_metric_logging",
                "auto_param_logging",
            )
        }
        if (
            project_config.get("_template_workflow") != "inference"
            and project_config.get("trainer", {}).get("resume_from") is not None
        ):
            resume_class = (
                comet_ml.ExistingOfflineExperiment
                if offline
                else comet_ml.ExistingExperiment
            )
            self.exp = resume_class(experiment_key=self.run_id, **capture)
        else:
            experiment_class = (
                comet_ml.OfflineExperiment if offline else comet_ml.Experiment
            )
            self.exp = experiment_class(
                project_name=project_name,
                workspace=workspace,
                experiment_key=self.run_id,
                **capture,
            )
            try:
                if run_name is not None:
                    self.exp.set_name(run_name)
                self.exp.log_parameters(parameters=project_config)
            except BaseException:
                try:
                    self.exp.end()
                except BaseException:
                    logger.exception("Comet cleanup failed after setup failed")
                raise

    def close(self) -> None:
        self.exp.end()

    def _write_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        self.exp.log_model(
            name="checkpoints", file_or_folder=checkpoint_path, overwrite=True
        )

    def _write_scalars(self, scalars: Mapping[str, float]) -> None:
        self.exp.log_metrics(dict(scalars), step=self.step)

    def _write_image(self, name: str, image: ImageData) -> None:
        self.exp.log_image(image_data=image, name=name, step=self.step)

    def _write_audio(
        self, name: str, samples: NDArray, sample_rate: int | None
    ) -> None:
        self.exp.log_audio(
            file_name=name, audio_data=samples, sample_rate=sample_rate, step=self.step
        )

    def _write_text(self, name: str, text: str) -> None:
        self.exp.log_text(text=text, step=self.step, metadata={"name": name})

    def _write_histogram(
        self, name: str, values: NDArray, bins: int | str | None
    ) -> None:
        self.exp.log_histogram_3d(values=values, name=name, step=self.step)

    def _write_table(self, name: str, table: pd.DataFrame) -> None:
        self.exp.set_step(self.step)
        self.exp.log_table(
            filename=name + ".csv",
            tabular_data=table,
            headers=[str(column) for column in table.columns],
        )
