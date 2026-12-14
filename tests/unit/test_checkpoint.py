import unittest
from copy import deepcopy
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from src.experiments.training import _monitor, _train
from src.trainer import Trainer
from src.trainer.checkpoint import load_weights, write_checkpoint
from src.utils.init import saving_init, training_output
from tests.support import IndexedExamples


class CheckpointTest(unittest.TestCase):
    def test_override_requires_an_owned_directory_and_contained_name(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (".", "..", str(root / "outside")):
                with (
                    self.subTest(name=name),
                    self.assertRaisesRegex(ValueError, "within"),
                ):
                    training_output(root / "saved", name)
            run = root / "unrelated"
            run.mkdir()
            sentinel = run / "keep.txt"
            sentinel.write_text("keep")
            config = OmegaConf.create(
                {"trainer": {"override": True}, "writer": {"id_length": 8}}
            )
            with self.assertRaisesRegex(ValueError, "unrecognized training directory"):
                saving_init(run, config)
            self.assertEqual(sentinel.read_text(), "keep")
            owned = root / "owned"
            saving_init(owned, config)
            original_id = config.writer.run_id
            (owned / "old.txt").touch()
            saving_init(owned, config)
            self.assertNotEqual(config.writer.run_id, original_id)
            self.assertFalse((owned / "old.txt").exists())

    def test_foreign_resume_paths_preserve_existing_snapshot(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            config = OmegaConf.create(
                {"trainer": {"resume_from": None}, "writer": {"id_length": 8}}
            )
            saving_init(run, config)
            original = (run / "config.yaml").read_bytes()
            foreign = root / "checkpoint.pth"
            foreign.touch()
            (run / "link.pth").symlink_to(foreign)
            for path in (str(foreign), "../checkpoint.pth", "link.pth"):
                with self.subTest(path=path):
                    config.trainer.resume_from = path
                    with self.assertRaisesRegex(ValueError, "inside the training run"):
                        saving_init(run, config)
                    self.assertEqual((run / "config.yaml").read_bytes(), original)
                    self.assertFalse(list(run.glob("resume-*")))

    def test_resume_preserves_original_snapshot_and_run_id(self) -> None:
        with TemporaryDirectory() as directory:
            run = Path(directory).resolve() / "run"
            config = OmegaConf.create(
                {
                    "trainer": {"resume_from": None},
                    "writer": {"id_length": 8},
                }
            )
            with patch("src.utils.init.log_git_commit_and_patch") as snapshot:
                saving_init(run, config)
                original = (run / "config.yaml").read_bytes()
                run_id = config.writer.run_id
                (run / "checkpoint-epoch1.pth").touch()
                config.trainer.resume_from = "checkpoint-epoch1.pth"
                saving_init(run, config)

                self.assertEqual(config.writer.run_id, run_id)
                self.assertEqual((run / "config.yaml").read_bytes(), original)
                (resume_config,) = run.glob("resume-*/config.yaml")
                self.assertEqual(
                    OmegaConf.load(resume_config).trainer.resume_from,
                    "checkpoint-epoch1.pth",
                )
                snapshot.assert_called_with(resume_config.parent)

    def test_resume_restores_best_and_patience_only_for_same_monitor(self) -> None:
        saved_config = OmegaConf.create(
            {
                "trainer": {
                    "monitor": "max val_accuracy",
                    "n_epochs": 2,
                    "save_period": 1,
                    "resume_from": "checkpoint-epoch1.pth",
                },
                "writer": {"loss_names": ["loss"], "log_checkpoints": False},
                "model": {},
                "optimizer": {},
                "lr_scheduler": None,
            }
        )
        model = nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        checkpoint = {
            "epoch": 1,
            "monitor_best": 0.42,
            "not_improved_count": 2,
            "config": saved_config,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        for monitor, best, count in [
            ("max val_accuracy", 0.42, 2),
            ("min val_loss", float("inf"), 0),
        ]:
            with self.subTest(monitor=monitor), TemporaryDirectory() as directory:
                config = deepcopy(saved_config)
                config.trainer.monitor = monitor
                trainer = Trainer(
                    model=model,
                    criterion=nn.CrossEntropyLoss(),
                    metrics={"train": [], "inference": []},
                    optimizer=optimizer,
                    lr_scheduler=None,
                    config=config,
                    device="cpu",
                    dataloaders={"train": DataLoader(IndexedExamples(), batch_size=10)},
                    logger=getLogger(__name__),
                    writer=Mock(),
                )
                root = Path(directory)
                torch.save(checkpoint, root / "checkpoint-epoch1.pth")
                with (
                    patch.object(trainer, "train_epoch", return_value={}) as epoch,
                    patch.object(
                        trainer,
                        "validate",
                        return_value={"val_accuracy": 0.0, "val_loss": float("inf")},
                    ),
                ):
                    output, _ = _train(trainer, root, _monitor(monitor))
                epoch.assert_called_once_with(2)
                restored = torch.load(output, weights_only=False)
                self.assertEqual(restored["monitor_best"], best)
                self.assertEqual(restored["not_improved_count"], count + 1)

    def test_failed_checkpoint_write_preserves_previous_file(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            checkpoint.write_bytes(b"complete")
            with (
                patch(
                    "src.trainer.checkpoint.torch.save", side_effect=OSError("failed")
                ),
                self.assertRaises(OSError),
            ):
                write_checkpoint({"epoch": 1}, checkpoint)

            self.assertEqual(checkpoint.read_bytes(), b"complete")
            self.assertEqual(list(checkpoint.parent.iterdir()), [checkpoint])

    def test_loading_model_weights_deserializes_on_cpu(self) -> None:
        model = nn.Linear(2, 2)
        with patch(
            "src.trainer.checkpoint.torch.load",
            return_value={"state_dict": model.state_dict(), "optimizer": {}},
        ) as load:
            load_weights(model, "checkpoint.pth")
        load.assert_called_once_with(
            "checkpoint.pth", map_location="cpu", weights_only=False
        )
