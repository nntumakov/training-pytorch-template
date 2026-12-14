import unittest
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from src.datasets import DatasetItem
from src.datasets.utils.collate import Batch
from src.datasets.utils.core import get_dataloaders
from src.experiments import TrainExperiment
from src.experiments.evaluation import evaluate
from src.metrics.tracker import MetricTracker
from src.model import BaselineModel
from src.trainer import Trainer
from src.utils.io import directory_lock
from tests.support import PlainClassifier, RecordingWriter, recipe


def collate_features(items: list[DatasetItem], width: int) -> Batch:
    return {"features": torch.stack([item["data_object"][:width] for item in items])}


@contextmanager
def acquired_writers(
    close_error: Exception | None = None,
) -> Generator[list[RecordingWriter]]:
    acquired: list[RecordingWriter] = []
    initialize = RecordingWriter.__init__

    def record(writer: RecordingWriter, *args: object, **kwargs: object) -> None:
        initialize(writer, *args, **kwargs)
        writer.close_error = close_error
        acquired.append(writer)

    with patch.object(RecordingWriter, "__init__", new=record):
        yield acquired


class ComponentWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        data = TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.root = Path(data.name)
        root_patch = patch("src.datasets.example.ROOT_PATH", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_custom_writer_and_plain_modules_through_hydra(self) -> None:
        for upload in (True, False):
            with self.subTest(upload=upload):
                config = recipe(
                    **{
                        "writer.log_checkpoints": str(upload),
                        "model._target_": "tests.support.PlainClassifier",
                    }
                )
                config.loss_function._target_ = "tests.support.PlainLoss"
                directory = self.root / f"run-{upload}"
                with acquired_writers() as acquired:
                    experiment = TrainExperiment(config, output_dir=directory)
                    result = experiment.run()
                (writer,) = acquired
                self.assertIsInstance(result.model, PlainClassifier)
                self.assertIn("val_MulticlassAccuracy", result.metrics)
                self.assertIn((0, "train"), writer.steps)
                self.assertIn((1, "val"), writer.steps)
                self.assertIn("loss", {name for name, _ in writer.scalars})
                self.assertEqual(writer.closed, 1)
                self.assertTrue((directory / "checkpoint-epoch1.pth").is_file())
                self.assertEqual(bool(writer.checkpoints), upload)

    def test_writer_cleanup_preserves_primary_error(self) -> None:
        scenarios = (
            ("Trainer", ValueError("setup failed"), None),
            ("_train", KeyboardInterrupt(), None),
            ("_train", ValueError("fit failed"), RuntimeError("close failed")),
            ("_train", None, RuntimeError("close failed")),
        )
        for index, (target, failure, close_error) in enumerate(scenarios):
            with self.subTest(target=target, failure=failure, close=close_error):
                directory = self.root / f"cleanup-{index}"
                expected = failure if failure is not None else close_error
                assert expected is not None
                with (
                    acquired_writers(close_error) as acquired,
                    patch(
                        f"src.experiments.training.{target}",
                        side_effect=failure,
                        return_value=(directory / "model.pth", None),
                    ),
                    self.assertRaises(type(expected)) as error,
                ):
                    TrainExperiment(recipe(), output_dir=directory).run()
                (writer,) = acquired
                self.assertIs(error.exception, expected)
                self.assertEqual(writer.closed, 1)
                if failure is not None and close_error is not None:
                    self.assertIn(
                        "Writer cleanup failed", (directory / "info.log").read_text()
                    )

    def test_existing_config_selects_the_baseline_model(self) -> None:
        result = TrainExperiment(recipe(), output_dir=self.root / "baseline").run()
        self.assertIsInstance(result.model, BaselineModel)

    def test_configured_collator_reaches_training_and_evaluation(self) -> None:
        config = recipe(
            **{
                "+dataloader.collate_fn": f"{{_target_:{__name__}.collate_features,_partial_:true,width:7}}"
            }
        )
        for training in (True, False):
            loaders, _ = get_dataloaders(config, "cpu", training=training)
            for loader in loaders.values():
                batch = next(iter(loader))
                self.assertEqual(tuple(batch["features"].shape), (10, 7))

    def test_hydra_can_select_task_loops(self) -> None:
        config = recipe(
            **{
                "trainer.factory": "{_target_:tests.support.ConfiguredTrainer}",
                "trainer.monitor": "'max val_custom'",
                "inferencer.factory": "{_target_:tests.support.ConfiguredInferencer}",
            }
        )
        experiment = TrainExperiment(config, output_dir=self.root / "configured")
        result = experiment.run()
        self.assertEqual(experiment.selection_score, 1.0)
        self.assertEqual(result.metrics["val_custom"], 2.0)

    def test_competing_training_cannot_claim_an_active_directory(self) -> None:
        directory = self.root / "claimed"
        with directory_lock(directory):
            with self.assertRaisesRegex(ValueError, "Directory is already in use"):
                TrainExperiment(recipe(), output_dir=directory).fit()
            self.assertFalse(directory.exists())
        result = TrainExperiment(recipe(), output_dir=directory).fit()
        self.assertTrue(result.checkpoint.is_file())

    def test_oom_skip_precedes_optimizer_and_metric_updates(self) -> None:
        config = recipe(**{"trainer.skip_oom": "true", "trainer.epoch_len": "2"})
        original = BaselineModel.forward
        failed = False

        def forward(model: BaselineModel, **batch: Any) -> dict[str, torch.Tensor]:
            nonlocal failed
            if model.training and not failed:
                failed = True
                raise torch.cuda.OutOfMemoryError("forward OOM")
            return original(model, **batch)

        skipped = self.root / "skip-oom"
        with patch.object(BaselineModel, "forward", new=forward):
            fit = TrainExperiment(config, output_dir=skipped).fit()
        checkpoint = torch.load(fit.checkpoint, weights_only=False)
        self.assertEqual(checkpoint["lr_scheduler"]["last_epoch"], 1)
        for state in checkpoint["optimizer"]["state"].values():
            self.assertEqual(state["step"].item(), 1)
        self.assertIn("batch.skipped", (skipped / "info.log").read_text())

        rejected = self.root / "failed-oom"
        with (
            patch.object(
                MetricTracker,
                "update_batch",
                side_effect=torch.cuda.OutOfMemoryError("metric OOM"),
            ),
            self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "metric OOM"),
        ):
            TrainExperiment(config, output_dir=rejected).fit()
        self.assertNotIn("batch.skipped", (rejected / "info.log").read_text())
        self.assertFalse(list(rejected.glob("*.pth")))

    def test_writer_gets_private_metadata_and_closes_after_evaluation(
        self,
    ) -> None:
        config = recipe()
        original = OmegaConf.to_yaml(config)
        initialize = RecordingWriter.__init__
        acquired: list[RecordingWriter] = []

        def mutate_metadata(
            writer: RecordingWriter,
            logger: object,
            metadata: dict[str, Any],
            **kwargs: object,
        ) -> None:
            initialize(writer, logger, metadata, **kwargs)
            self.assertEqual(metadata["lr_scheduler"]["step_size"], 1)
            metadata["lr_scheduler"]["step_size"] = 999
            metadata["trainer"]["epoch_len"] = 999
            acquired.append(writer)

        directory = self.root / "metadata"
        images: list[str] = []

        def record_image(name: str, path: Path) -> None:
            self.assertEqual(acquired[0].closed, 0)
            self.assertTrue(path.is_file())
            images.append(name)

        def evaluate_before_close(
            *args: Any, **kwargs: Any
        ) -> dict[str, dict[str, float]]:
            self.assertEqual([writer.closed for writer in acquired], [0])
            return evaluate(*args, **kwargs)

        with (
            patch.object(RecordingWriter, "__init__", new=mutate_metadata),
            patch.object(RecordingWriter, "add_image", side_effect=record_image),
            patch(
                "src.experiments.training.evaluate", side_effect=evaluate_before_close
            ) as final,
        ):
            TrainExperiment(config, output_dir=directory).run()
        final.assert_called_once()
        self.assertEqual([writer.closed for writer in acquired], [1])
        self.assertEqual(
            set(images), {"plots/loss", "plots/metrics", "plots/optimizer"}
        )
        self.assertFalse((directory / "plots").exists())
        state = torch.load(directory / "checkpoint-epoch1.pth", weights_only=False)
        self.assertEqual(state["lr_scheduler"]["step_size"], 1)
        self.assertEqual(state["config"].trainer.epoch_len, 1)
        self.assertEqual(OmegaConf.to_yaml(config), original)

    def test_all_due_checkpoints_survive_the_first_upload_failure(self) -> None:
        directory = self.root / "upload-failure"
        failure = RuntimeError("upload failed")
        with (
            acquired_writers() as acquired,
            patch.object(
                RecordingWriter, "add_checkpoint", side_effect=failure
            ) as upload,
            self.assertRaises(RuntimeError) as caught,
        ):
            TrainExperiment(
                recipe(**{"writer.log_checkpoints": "true"}), output_dir=directory
            ).run()
        self.assertIs(caught.exception, failure)
        upload.assert_called_once()
        self.assertEqual([writer.closed for writer in acquired], [1])
        for filename in ("model_best.pth", "checkpoint-epoch1.pth"):
            saved = torch.load(directory / filename, weights_only=False)
            self.assertEqual(saved["epoch"], 1)

    def test_custom_loss_weights_drive_selection_and_partition_hooks(self) -> None:
        config = recipe(
            **{
                "dataloader.batch_size": "2",
                "trainer.monitor": "'min val_loss'",
                "trainer.loss_weight_key": "observations",
                "writer.loss_names": "[loss,auxiliary]",
            }
        )
        config.datasets.train = {"_target_": "tests.support.WeightedExamples"}
        config.datasets.val = {"_target_": "tests.support.WeightedExamples"}
        config.loss_function._target_ = "tests.support.WeightedLoss"
        config.metrics.inference.append({"_target_": "tests.support.ObservationCount"})
        batches: list[tuple[int, str, Batch]] = []

        class CustomTrainer(Trainer):
            def _log_batch(
                self, batch_idx: int, batch: Batch, mode: str = "train"
            ) -> None:
                batches.append((batch_idx, mode, batch))

        directory = self.root / "weighted"
        experiment = TrainExperiment(
            config, output_dir=directory, trainer_factory=CustomTrainer
        )
        with acquired_writers() as acquired:
            result = experiment.run()
        self.assertAlmostEqual(experiment.selection_score or 0, 5 / 3)
        writer = acquired[0]
        val_start = writer.scalars.index(("loss", 5 / 3))
        self.assertIn(("auxiliary", 5 / 3), writer.scalars[val_start:])
        self.assertEqual(result.metrics["val_observations"], 3.0)
        batch_idx, mode, last = batches[-1]
        self.assertEqual((batch_idx, mode), (1, "val"))
        self.assertEqual(
            set(last),
            {"data_object", "labels", "logits", "loss", "auxiliary", "observations"},
        )
        self.assertEqual(last["labels"].tolist(), [3])
        self.assertEqual(
            torch.load(directory / "model_best.pth", weights_only=False)[
                "monitor_best"
            ],
            5 / 3,
        )
