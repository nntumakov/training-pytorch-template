import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from src.experiments import TrainExperiment
from src.trainer import Trainer
from tests.support import StatefulLoss, recipe


class TrainingPersistenceTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        data = patch("src.datasets.example.ROOT_PATH", self.root)
        data.start()
        self.addCleanup(data.stop)

    @staticmethod
    def checkpoint(directory: Path, epoch: int = 1) -> dict[str, Any]:
        return torch.load(
            directory / f"checkpoint-epoch{epoch}.pth", weights_only=False
        )

    def test_resume_restores_compatible_loss_and_accepts_changed_and_legacy_recipes(
        self,
    ) -> None:
        base = self.root / "criterion"
        training = recipe(
            **{
                "loss_function._target_": "tests.support.StatefulLoss",
                "+loss_function.initial": "10",
            }
        )
        TrainExperiment(training, output_dir=base).run()
        for path in (base / "checkpoint-epoch1.pth", base / "model_best.pth"):
            state = torch.load(path, weights_only=False)
            self.assertEqual(
                state["criterion_state_dict"]["training_batches"].item(), 11
            )

        for name, initial, expected in (
            ("compatible", 10, 11),
            ("changed", 50, 50),
            ("legacy", 10, 10),
        ):
            with self.subTest(name=name):
                directory = self.root / name
                shutil.copytree(base, directory)
                if name == "legacy":
                    state = self.checkpoint(directory)
                    del state["criterion_state_dict"]
                    del state["epoch_history"]
                    torch.save(state, directory / "checkpoint-epoch1.pth")
                config = recipe(
                    **{
                        "loss_function._target_": "tests.support.StatefulLoss",
                        "+loss_function.initial": str(initial),
                        "trainer.n_epochs": "2",
                        "trainer.resume_from": "checkpoint-epoch1.pth",
                    }
                )
                original = StatefulLoss.forward
                observed: list[int] = []

                def inspect(criterion: StatefulLoss, *args: Any, **kwargs: Any):
                    if criterion.training:
                        observed.append(
                            int(criterion.state_dict()["training_batches"].item())
                        )
                    return original(criterion, *args, **kwargs)

                with patch.object(StatefulLoss, "forward", new=inspect):
                    TrainExperiment(config, output_dir=directory).run()
                self.assertEqual(observed, [expected])
                resumed = self.checkpoint(directory, 2)
                epochs = [record["epoch"] for record in resumed["epoch_history"]]
                self.assertEqual(epochs, [2] if name == "legacy" else [1, 2])
                self.assertEqual(
                    resumed["criterion_state_dict"]["training_batches"].item(),
                    expected + 1,
                )

    def test_changed_optimizer_or_scheduler_restores_weights_with_two_fresh_states(
        self,
    ) -> None:
        base = self.root / "original"
        TrainExperiment(recipe(), output_dir=base).run()
        state = self.checkpoint(base)
        original = Trainer.train_epoch
        for key, value, expected_lr in (
            ("optimizer.lr", "0.002", 0.002),
            ("lr_scheduler.gamma", "0.5", 0.0003),
        ):
            with self.subTest(setting=key):
                directory = self.root / key
                shutil.copytree(base, directory)
                observed = []

                def inspect(trainer: Trainer, epoch: int) -> dict[str, float]:
                    self.assertEqual(epoch, 2)
                    torch.testing.assert_close(
                        trainer.model.state_dict(), state["state_dict"]
                    )
                    self.assertEqual(trainer.optimizer.state, {})
                    self.assertEqual(
                        trainer.optimizer.param_groups[0]["lr"], expected_lr
                    )
                    assert trainer.lr_scheduler is not None
                    self.assertEqual(trainer.lr_scheduler.last_epoch, 0)
                    observed.append(epoch)
                    return original(trainer, epoch)

                config = recipe(
                    **{
                        "trainer.n_epochs": "2",
                        "trainer.resume_from": "checkpoint-epoch1.pth",
                        key: value,
                    }
                )
                with patch.object(Trainer, "train_epoch", new=inspect):
                    TrainExperiment(config, output_dir=directory).run()
                self.assertEqual(observed, [2])
                resumed = self.checkpoint(directory, 2)
                self.assertEqual(resumed["lr_scheduler"]["last_epoch"], 1)
                for entry in resumed["optimizer"]["state"].values():
                    self.assertEqual(entry["step"].item(), 1)

    def test_interruption_after_a_completed_epoch_leaves_a_resumable_checkpoint(
        self,
    ) -> None:
        directory = self.root / "interrupted"
        original = Trainer.train_epoch
        failure = KeyboardInterrupt()

        def interrupt(trainer: Trainer, epoch: int) -> dict[str, float]:
            if epoch == 2:
                raise failure
            return original(trainer, epoch)

        config = recipe(**{"trainer.n_epochs": "2", "trainer.save_period": "1"})
        with (
            patch.object(Trainer, "train_epoch", new=interrupt),
            self.assertRaises(KeyboardInterrupt) as caught,
        ):
            TrainExperiment(config, output_dir=directory).run()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.checkpoint(directory)["epoch"], 1)
        self.assertFalse((directory / "checkpoint-epoch2.pth").exists())
        config.trainer.resume_from = "checkpoint-epoch1.pth"
        TrainExperiment(config, output_dir=directory).run()
        resumed = self.checkpoint(directory, 2)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["lr_scheduler"]["last_epoch"], 2)
        for entry in resumed["optimizer"]["state"].values():
            self.assertEqual(entry["step"].item(), 2)

    def test_weight_only_initialization_accepts_bare_and_wrapped_weights(self) -> None:
        base = self.root / "source"
        TrainExperiment(recipe(), output_dir=base).run()
        state = self.checkpoint(base)
        bare = self.root / "bare.pth"
        torch.save(state["state_dict"], bare)
        original = Trainer.train_epoch

        def inspect(trainer: Trainer, epoch: int) -> dict[str, float]:
            torch.testing.assert_close(trainer.model.state_dict(), state["state_dict"])
            self.assertEqual(trainer.optimizer.state, {})
            assert trainer.lr_scheduler is not None
            self.assertEqual(trainer.lr_scheduler.last_epoch, 0)
            self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0.0003)
            return original(trainer, epoch)

        run_ids = {state["config"].writer.run_id}
        for index, weights in enumerate((bare, base / "checkpoint-epoch1.pth")):
            with self.subTest(weights=weights):
                config = recipe(**{"+trainer.from_pretrained": str(weights)})
                output = self.root / f"initialized-{index}"
                with patch.object(Trainer, "train_epoch", new=inspect):
                    TrainExperiment(config, output_dir=output).run()
                saved = OmegaConf.load(output / "config.yaml")
                self.assertNotIn(saved.writer.run_id, run_ids)
                run_ids.add(saved.writer.run_id)
                self.assertEqual(self.checkpoint(output)["epoch"], 1)
