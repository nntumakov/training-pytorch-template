import json
import os
import sys
import unittest
from importlib.util import find_spec
from logging import INFO, Logger
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from matplotlib.figure import Figure
from omegaconf import OmegaConf

from src.experiments import TrainExperiment
from src.logger import ComposedLogger, LocalLogger, MLflowLogger
from src.logger.events import emit_event
from src.logger.runtime import writer_session
from src.utils.io import ROOT_PATH, read_json
from tests.support import recipe


class MLflowDependencyTest(unittest.TestCase):
    def test_missing_optional_sdk_has_installation_diagnostic(self) -> None:
        with (
            patch.dict(sys.modules, {"mlflow.tracking": None}),
            self.assertRaisesRegex(ImportError, "'mlflow' extra"),
        ):
            MLflowLogger()


@unittest.skipUnless(find_spec("mlflow"), "requires the mlflow extra")
class MLflowIntegrationTest(unittest.TestCase):
    def test_inference_and_resume_keep_training_association_ownership(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tracking = {
                "tracking_uri": f"sqlite:///{root / 'tracking.db'}",
                "artifact_location": (root / "artifacts").as_uri(),
            }
            logger = Logger(__name__, INFO)
            output = root / "shared"
            training = MLflowLogger(logger, {"trainer": {}}, run_id="owner", **tracking)
            with writer_session(training, logger, output):
                pass
            inference = MLflowLogger(logger, {"inferencer": {}}, **tracking)
            with writer_session(inference, logger, output):
                pass
            self.assertNotEqual(inference.tracking_run_id, training.tracking_run_id)
            self.assertEqual(
                read_json(output / "mlflow-inference-run.json")["run_id"],
                inference.tracking_run_id,
            )
            resumed_config = {"trainer": {"resume_from": "checkpoint.pth"}}
            resumed = MLflowLogger(logger, resumed_config, run_id="owner", **tracking)
            with writer_session(resumed, logger, output):
                self.assertEqual(resumed.tracking_run_id, training.tracking_run_id)
            foreign = MLflowLogger(logger, resumed_config, run_id="other", **tracking)
            with self.assertRaisesRegex(ValueError, "different template run"):
                foreign.bind_output(output)

    def test_composed_tracking_experiments_resume_independently(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            uri = f"sqlite:///{root / 'tracking.db'}"
            artifacts = (root / "artifacts").as_uri()
            output = root / "run"
            logger = Logger(__name__, INFO)

            def trackers(names: tuple[str, ...], resume: bool) -> list[MLflowLogger]:
                return [
                    MLflowLogger(
                        logger,
                        {
                            "trainer": {
                                "resume_from": "checkpoint.pth" if resume else None
                            }
                        },
                        tracking_uri=uri,
                        artifact_location=artifacts,
                        experiment_name=name,
                    )
                    for name in names
                ]

            first = trackers(("primary", "secondary"), resume=False)
            with writer_session(ComposedLogger(*first), logger, output):
                run_ids = {
                    writer.experiment_name: writer.tracking_run_id for writer in first
                }
            self.assertEqual(len(set(run_ids.values())), 2)
            self.assertEqual(
                read_json(output / "mlflow-run.json")["run_id"], run_ids["primary"]
            )
            second = trackers(("secondary", "primary"), resume=True)
            with writer_session(ComposedLogger(*second), logger, output):
                self.assertEqual(
                    {
                        writer.experiment_name: writer.tracking_run_id
                        for writer in second
                    },
                    run_ids,
                )
            (unknown,) = trackers(("unknown",), resume=True)
            with self.assertRaisesRegex(ValueError, "original tracking destination"):
                unknown.bind_output(output)

    def test_python_composition_records_final_evaluation_status_on_resume(self) -> None:
        from mlflow.tracking import MlflowClient

        with TemporaryDirectory() as directory:
            root = Path(directory)
            uri = f"sqlite:///{root / 'tracking.db'}"
            artifacts = (root / "artifacts").as_uri()
            output = root / "run"
            config = recipe()
            client = MlflowClient(tracking_uri=uri)

            def writer_factory(
                logger: Logger, metadata: dict[str, Any]
            ) -> ComposedLogger:
                return ComposedLogger(
                    MLflowLogger(
                        logger,
                        metadata,
                        tracking_uri=uri,
                        artifact_location=artifacts,
                        run_id=metadata["writer"]["run_id"],
                    ),
                    LocalLogger(),
                )

            experiment = TrainExperiment(
                config, output_dir=output, writer_factory=writer_factory
            )
            with patch("src.datasets.example.ROOT_PATH", root):
                experiment.run()
                run_id = read_json(output / "mlflow-run.json")["run_id"]
                config.trainer.resume_from = "checkpoint-epoch1.pth"
                for failure, status, outcome in (
                    (ValueError("evaluation error"), "FAILED", "failed"),
                    (KeyboardInterrupt(), "KILLED", "interrupted"),
                ):
                    with (
                        patch(
                            "src.experiments.evaluation.Inferencer.run_inference",
                            side_effect=failure,
                        ),
                        self.assertRaises(type(failure)) as caught,
                    ):
                        experiment.run()
                    self.assertIs(caught.exception, failure)
                    self.assertEqual(
                        read_json(output / "mlflow-run.json")["run_id"], run_id
                    )
                    self.assertEqual(client.get_run(run_id).info.status, status)
                    events = [
                        json.loads(line)
                        for line in (output / "events.jsonl").read_text().splitlines()
                    ]
                    self.assertEqual(
                        [event["name"] for event in events[-2:]],
                        [f"evaluation.{outcome}", f"experiment.{outcome}"],
                    )
                    self.assertIn(type(failure).__name__, events[-2]["exception"])
            self.assertEqual(
                [
                    metric.step
                    for metric in client.get_metric_history(run_id, "loss_val")
                ],
                [1],
            )

    def test_standalone_hydra_writer_artifacts_and_resumed_status(self) -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        with TemporaryDirectory() as directory:
            root = Path(directory)
            uri = f"sqlite:///{root / 'tracking.db'}"
            artifact_location = (root / "artifacts").as_uri()
            output = root / "run"
            logger = Logger(__name__, INFO)
            client = MlflowClient(tracking_uri=uri)
            caller_experiment = client.create_experiment("caller", artifact_location)
            previous_uri = mlflow.get_tracking_uri()
            self.addCleanup(mlflow.set_tracking_uri, previous_uri)

            with (
                patch.dict(os.environ, {"MLFLOW_TRACKING_URI": uri}),
                initialize_config_dir(
                    config_dir=str(ROOT_PATH / "configs"), version_base=None
                ),
            ):
                mlflow.set_tracking_uri(uri)
                config = compose(
                    "baseline",
                    overrides=[
                        "writer=mlflow",
                        "writer.run_name=smoke",
                        "writer.run_id=template-id",
                        f"writer.tracking_uri={uri}",
                        f"writer.artifact_location={artifact_location}",
                    ],
                )
                with mlflow.start_run(experiment_id=caller_experiment) as caller:
                    writer = instantiate(
                        config.writer,
                        logger,
                        OmegaConf.to_container(config, resolve=True),
                    )
                    self.assertIsInstance(writer, MLflowLogger)
                    with writer_session(writer, logger):
                        writer.bind_output(output)
                        writer.set_step(4, "val")
                        writer.add_scalar("loss", 0.25)
                        emit_event(logger, "validation.completed", split="val")
                        writer.add_json("state", {"ok": True})
                        writer.add_plot("plots/loss", Figure())
                        writer.add_audio("signal", torch.zeros(4), 8000)
                        checkpoint = output / "checkpoint.pth"
                        checkpoint.write_bytes(b"weights")
                        writer.add_checkpoint(str(checkpoint), str(output))
                    active = mlflow.active_run()
                    assert active is not None
                    self.assertEqual(active.info.run_id, caller.info.run_id)

                run_id = read_json(output / "mlflow-run.json")["run_id"]
                self.assertEqual(client.get_run(run_id).info.status, "FINISHED")
                self.assertEqual(
                    client.get_run(run_id).data.tags["template.run_id"], "template-id"
                )
                (metric,) = client.get_metric_history(run_id, "loss_val")
                self.assertEqual((metric.step, metric.value), (4, 0.25))
                for folder, expected in (
                    ("plots", "plots/loss.png"),
                    ("checkpoints", "checkpoints/checkpoint.pth"),
                    ("media/4", "media/4/signal_val.wav"),
                    (None, "state.json"),
                ):
                    artifacts = client.list_artifacts(run_id, folder)
                    self.assertIn(expected, {entry.path for entry in artifacts})
                (event_folder,) = client.list_artifacts(run_id, "events")
                (event_file,) = client.list_artifacts(run_id, event_folder.path)
                downloaded = Path(
                    client.download_artifacts(run_id, event_file.path, directory)
                )
                event = json.loads(downloaded.read_text())
                self.assertEqual(event["name"], "validation.completed")
                self.assertEqual(event["fields"], {"split": "val"})
                self.assertEqual(
                    {path.name for path in output.iterdir()},
                    {"checkpoint.pth", "mlflow-run.json"},
                )

                config.trainer.resume_from = "checkpoint.pth"
                for exception, status in (
                    (ValueError, "FAILED"),
                    (KeyboardInterrupt, "KILLED"),
                ):
                    resumed = instantiate(
                        config.writer,
                        logger,
                        OmegaConf.to_container(config, resolve=True),
                    )
                    with self.assertRaises(exception), writer_session(resumed, logger):
                        resumed.bind_output(output)
                        self.assertEqual(client.get_run(run_id).info.status, "RUNNING")
                        raise exception()
                    self.assertEqual(client.get_run(run_id).info.status, status)
                    self.assertEqual(
                        read_json(output / "mlflow-run.json")["run_id"], run_id
                    )
