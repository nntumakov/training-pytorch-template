import json
import os
import unittest
from copy import deepcopy
from importlib.util import find_spec
from logging import Logger, getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn

from src.experiments import (
    OptunaExperiment,
    TrainExperiment,
    TrainingResult,
)
from src.experiments.evaluation import evaluate
from src.trainer import Trainer
from src.utils.io import ROOT_PATH, read_json
from tests.support import RecordingWriter


class ExperimentWorkflowTest(unittest.TestCase):
    def test_resolved_optimizer_value_is_compared_across_invocations(self) -> None:
        training = self.training_recipe()
        training.optimizer.lr = "${oc.decode:${oc.env:TEMPLATE_TEST_LR}}"
        root = self.data_root / "resolved-resume"
        with patch.dict(os.environ, {"TEMPLATE_TEST_LR": "0.007"}):
            TrainExperiment(training, output_dir=root).fit()
        first = torch.load(root / "checkpoint-epoch1.pth", weights_only=False)
        self.assertEqual(first["resolved_settings"]["optimizer"]["lr"], 0.007)
        training.trainer.resume_from = "checkpoint-epoch1.pth"
        training.trainer.n_epochs = 2
        with patch.dict(os.environ, {"TEMPLATE_TEST_LR": "0.01"}):
            TrainExperiment(training, output_dir=root).fit()
        second = torch.load(root / "checkpoint-epoch2.pth", weights_only=False)
        self.assertAlmostEqual(second["optimizer"]["param_groups"][0]["lr"], 0.009)
        self.assertEqual(second["lr_scheduler"]["last_epoch"], 1)

    def test_resume_rejects_a_checkpoint_copied_from_another_run(self) -> None:
        training = self.training_recipe()
        first = TrainExperiment(training, output_dir=self.data_root / "source").fit()
        destination = self.data_root / "destination"
        TrainExperiment(training, output_dir=destination).fit()
        checkpoint = destination / "foreign.pth"
        checkpoint.write_bytes(first.checkpoint.read_bytes())
        training.trainer.resume_from = checkpoint.name
        with self.assertRaisesRegex(ValueError, "different training run"):
            TrainExperiment(training, output_dir=destination).fit()

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_study_can_select_with_a_criterion_dependent_metric(self) -> None:
        training = self.training_recipe()
        training.metrics.inference = [
            {"_target_": "tests.support.CriterionValue", "name": "criterion_value"}
        ]
        study = OptunaExperiment(
            training,
            self.evaluation_recipe(),
            space={},
            metric="criterion_value",
            direction="minimize",
            n_trials=2,
            final_splits=("test",),
            output_dir=self.data_root / "criterion-study",
        )
        with patch("src.experiments.tuning.evaluate", wraps=evaluate) as final:
            result = study.run()
        final.assert_called_once()
        self.assertEqual(
            [trial.status for trial in study.trials], ["complete", "complete"]
        )
        self.assertIn("test_MulticlassAccuracy", result.metrics)

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_persistent_study_keeps_journal_when_metric_reporting_fails(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "study"
            experiment = OptunaExperiment(
                self.training_recipe(),
                self.evaluation_recipe(),
                space={},
                metric="MulticlassAccuracy",
                direction="maximize",
                n_trials=1,
                output_dir=root,
                study_writer_factory=RecordingWriter,
            )

            def run_candidate(candidate: TrainExperiment) -> TrainingResult:
                assert candidate.output_dir is not None
                return TrainingResult(
                    nn.Linear(1, 1), candidate.output_dir / "fit.pth", 0.5
                )

            with (
                patch.object(
                    TrainExperiment, "fit", autospec=True, side_effect=run_candidate
                ),
                patch.object(
                    RecordingWriter,
                    "add_scalar",
                    side_effect=OSError("tracking unavailable"),
                ),
                self.assertRaisesRegex(OSError, "tracking unavailable"),
            ):
                experiment.run()
            journal = read_json(root / "study.json")
            self.assertEqual(journal["best_trial"], 0)
            (candidate,) = journal["trials"]
            self.assertEqual(
                (candidate["status"], candidate["score"]), ("complete", 0.5)
            )

    def test_resuming_a_branch_finds_the_numbered_best_checkpoint(self) -> None:
        training = self.training_recipe("trainer.n_epochs=3", "trainer.save_period=1")
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "run"
            with patch.object(
                Trainer,
                "validate",
                side_effect=[
                    {"val_MulticlassAccuracy": value} for value in (0.8, 0.7, 0.9)
                ],
            ):
                TrainExperiment(training, output_dir=root).run()
            resume_path = root / "checkpoint-epoch2.pth"
            legacy_state = torch.load(resume_path, weights_only=False)
            del legacy_state["best_epoch"]
            torch.save(legacy_state, resume_path)
            training.trainer.resume_from = "checkpoint-epoch2.pth"
            experiment = TrainExperiment(training, output_dir=root)
            with patch.object(
                Trainer, "validate", return_value={"val_MulticlassAccuracy": 0.6}
            ):
                result = experiment.run()

            best = root / "checkpoint-epoch1.pth"
            self.assertEqual(experiment.checkpoint, best)
            self.assertEqual(experiment.selection_score, 0.8)
            history = read_json(root / "plots" / "history.json")
            self.assertEqual(
                [record["validation"]["val_MulticlassAccuracy"] for record in history],
                [0.8, 0.7, 0.6],
            )
            self.assertEqual((root / "model_best.pth").read_bytes(), best.read_bytes())
            state = torch.load(best, weights_only=False)["state_dict"]
            for name, value in result.model.state_dict().items():
                torch.testing.assert_close(value, state[name])

    def test_evaluating_train_split_keeps_the_full_dataset_order(self) -> None:
        config = compose(
            "inference",
            overrides=[
                "datasets=example",
                "inferencer.device=cpu",
                "dataloader.num_workers=0",
            ],
        )
        model: nn.Module = instantiate(config.model)
        dataset = instantiate(config.datasets.train)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            evaluate(config, model=model, splits=("train",), output_dir=root)
            for index in range(len(dataset)):
                output = torch.load(
                    root / "train" / f"output_{index}.pth", weights_only=True
                )
                self.assertEqual(output["label"].item(), dataset[index]["labels"])
            self.assertEqual(len(list((root / "train").glob("*.pth"))), 35)

    def test_stochastic_evaluation_matches_loaded_and_in_memory_weights(self) -> None:
        config = self.evaluation_recipe()
        config.transforms.batch_transforms.inference.data_object = {
            "_target_": "torch.nn.Dropout",
            "p": 0.6,
        }
        model: nn.Module = instantiate(config.model)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "weights.pth"
            torch.save(model.state_dict(), checkpoint)
            config.inferencer.from_pretrained = str(checkpoint)
            in_memory = evaluate(
                config, model=model, splits=("test",), output_dir=root / "memory"
            )
            loaded = evaluate(config, splits=("test",), output_dir=root / "checkpoint")
            self.assertEqual(in_memory, loaded)
            for path in (root / "memory/test").glob("*.pth"):
                first = torch.load(path, weights_only=True)["pred_label"]
                second = torch.load(
                    root / "checkpoint/test" / path.name, weights_only=True
                )["pred_label"]
                torch.testing.assert_close(first, second)

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_study_rejects_empty_validation_before_test(self) -> None:
        experiment = OptunaExperiment(
            self.training_recipe("datasets.val.limit=0"),
            self.evaluation_recipe(),
            space={},
            metric="MulticlassAccuracy",
            direction="maximize",
            n_trials=1,
            final_splits=("test",),
        )
        with (
            patch("src.experiments.tuning.evaluate") as evaluate_final,
            self.assertRaisesRegex(RuntimeError, "No eligible trial"),
        ):
            experiment.run()
        evaluate_final.assert_not_called()
        self.assertIsNone(experiment.winner)
        self.assertEqual(experiment.trials[0].status, "failed")
        self.assertIn("contains no batches", experiment.trials[0].error or "")

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_study_minimizes_loss_using_hydra_categorical_space(self) -> None:
        tuning = compose("tuning")
        with open_dict(tuning.space):
            tuning.space["optimizer.lr"] = {
                "type": "categorical",
                "choices": [0.0001, 0.001],
            }
        with TemporaryDirectory() as directory:
            experiment = OptunaExperiment(
                self.training_recipe(),
                self.evaluation_recipe(),
                space=tuning.space,
                metric="loss",
                direction="minimize",
                n_trials=2,
                output_dir=Path(directory) / "study",
            )
            experiment.run()
            assert (
                experiment.winner is not None
                and experiment.winner.checkpoint is not None
            )
            scores = [
                trial.score for trial in experiment.trials if trial.score is not None
            ]
            self.assertEqual(len(scores), 2)
            self.assertEqual(experiment.winner.score, min(scores))
            checkpoint = torch.load(experiment.winner.checkpoint, weights_only=False)
            self.assertEqual(experiment.winner.score, checkpoint["monitor_best"])

    def test_best_epoch_and_last_epoch_are_distinct(self) -> None:
        training = self.training_recipe("trainer.n_epochs=4", "trainer.early_stop=1")
        epoch_models: dict[int, dict[str, torch.Tensor]] = {}

        def train_epoch(trainer: Trainer, epoch: int) -> dict[str, float]:
            with torch.no_grad():
                for parameter in trainer.model.parameters():
                    parameter.fill_(epoch)
            epoch_models[epoch] = deepcopy(trainer.model.state_dict())
            return {}

        with (
            TemporaryDirectory() as directory,
            patch.object(Trainer, "train_epoch", train_epoch),
        ):
            root = Path(directory).resolve()
            with patch.object(
                Trainer,
                "validate",
                side_effect=[
                    {"val_MulticlassAccuracy": 1.0},
                    {"val_MulticlassAccuracy": 0.0},
                ],
            ):
                experiment = TrainExperiment(training, output_dir=root / "best")
                result = experiment.run()
            self.assertEqual(experiment.checkpoint, root / "best/model_best.pth")
            self.assertTrue((root / "best/checkpoint-epoch2.pth").is_file())
            self.assertFalse((root / "best/checkpoint-epoch3.pth").exists())
            for key, value in result.model.state_dict().items():
                torch.testing.assert_close(value, epoch_models[1][key])
            training.trainer.monitor = "off"
            training.trainer.n_epochs = 2
            with patch.object(Trainer, "validate", return_value={}):
                experiment = TrainExperiment(training, output_dir=root / "last")
                result = experiment.run()
            self.assertEqual(experiment.checkpoint, root / "last/checkpoint-epoch2.pth")
            for key, value in result.model.state_dict().items():
                torch.testing.assert_close(value, epoch_models[2][key])

    def test_python_runs_reuse_recipe_and_preserve_process_context(self) -> None:
        training = self.training_recipe()
        original = OmegaConf.to_yaml(training)
        hydra = GlobalHydra.instance().hydra
        handlers = getLogger().handlers[:]
        cwd = Path.cwd()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = TrainExperiment(training, output_dir=root / "first").run()
            second = TrainExperiment(training, output_dir=root / "second").run()

        self.assertIs(GlobalHydra.instance().hydra, hydra)
        self.assertEqual(handlers, getLogger().handlers)
        self.assertEqual(cwd, Path.cwd())
        self.assertEqual(original, OmegaConf.to_yaml(training))
        self.assertIsNot(first.model, second.model)
        self.assertEqual(first.metrics, second.metrics)
        for key, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[key])

    def test_evaluation_rejects_invalid_splits_and_can_skip_export(self) -> None:
        config = self.evaluation_recipe()
        model: nn.Module = instantiate(config.model)
        for splits, message in [
            (("missing",), "Unknown split"),
            (("val", "val"), "Duplicate split"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                evaluate(config, model=model, splits=splits)
        instantiate(config.datasets.test)
        with patch("src.trainer.inferencer.write_checkpoint") as save:
            self.assertEqual(
                set(evaluate(config, model=model, splits=("test",))), {"test"}
            )
            save.assert_not_called()

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_study_scores_validation_and_returns_the_evaluated_winner(self) -> None:
        training = self.training_recipe()
        with open_dict(training.datasets):
            training.datasets.test = {"_target_": "unavailable.TrialMustNotLoadTest"}
        final = self.evaluation_recipe()
        final_calls: list[nn.Module] = []

        def evaluate_winner(
            config: DictConfig,
            *,
            model: nn.Module,
            splits: tuple[str, ...],
            logger: Logger,
        ) -> dict[str, dict[str, float]]:
            self.assertEqual(splits, ("test",))
            final_calls.append(model)
            return evaluate(config, model=model, splits=splits, logger=logger)

        with TemporaryDirectory() as directory:
            experiment = OptunaExperiment(
                training,
                final,
                space={
                    "optimizer.lr": {"type": "float", "low": 0.0001, "high": 0.001},
                    "optimizer.weight_decay": {"type": "categorical", "choices": [0.0]},
                },
                metric="MulticlassAccuracy",
                direction="maximize",
                n_trials=2,
                final_splits=("test",),
                output_dir=Path(directory) / "study",
            )
            with open_dict(training.optimizer):
                training.optimizer.weight_decay = 0.0
            original = OmegaConf.to_yaml(training)
            with patch("src.experiments.tuning.evaluate", side_effect=evaluate_winner):
                result = experiment.run()
            self.assertEqual(len(final_calls), 1)
            self.assertIs(final_calls[0], result.model)
            self.assertEqual(
                set(result.metrics),
                {"test_MulticlassAccuracy", "test_MulticlassAccuracy2.0"},
            )
            self.assertEqual(original, OmegaConf.to_yaml(training))
            self.assertEqual(len(experiment.trials), 2)
            self.assertTrue(
                all(trial.status == "complete" for trial in experiment.trials)
            )
            assert (
                experiment.winner is not None
                and experiment.winner.checkpoint is not None
            )
            checkpoint = torch.load(experiment.winner.checkpoint, weights_only=False)
            for key, value in result.model.state_dict().items():
                torch.testing.assert_close(value, checkpoint["state_dict"][key])
            self.assertEqual(experiment.winner.score, checkpoint["monitor_best"])
            self.assertEqual(
                read_json(Path(directory) / "study/study.json")["best_trial"],
                experiment.winner.number,
            )

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_study_preserves_history_on_invalid_scores_and_interrupt(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "study"
            experiment = OptunaExperiment(
                self.training_recipe(),
                self.evaluation_recipe(),
                space={"optimizer.lr": {"type": "categorical", "choices": [0.001]}},
                metric="MulticlassAccuracy",
                direction="maximize",
                n_trials=4,
                final_splits=("test",),
                output_dir=root,
            )
            scores = iter(
                (
                    RuntimeError("broken candidate"),
                    float("nan"),
                    0.5,
                    KeyboardInterrupt(),
                )
            )

            def run_trial(trial: TrainExperiment) -> TrainingResult:
                outcome = next(scores)
                if isinstance(outcome, BaseException):
                    raise outcome
                assert trial.output_dir is not None
                return TrainingResult(
                    nn.Linear(1, 1), trial.output_dir / "fit.pth", outcome
                )

            with (
                patch.object(
                    TrainExperiment, "fit", autospec=True, side_effect=run_trial
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                experiment.run()
            history = read_json(root / "study.json")
            self.assertEqual(
                [trial["status"] for trial in history["trials"]],
                ["failed", "failed", "complete"],
            )
            self.assertEqual(history["best_trial"], 2)
            events = [
                json.loads(line)
                for line in (root / "events.jsonl").read_text().splitlines()
            ]
            interrupted = [
                event for event in events if event["name"] == "trial.interrupted"
            ]
            (event,) = interrupted
            self.assertEqual(event["fields"]["trial"], 3)
            self.assertGreaterEqual(event["fields"]["elapsed_ms"], 0)
            self.assertIn("KeyboardInterrupt", event["exception"])

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_invalid_search_is_rejected_before_training(self) -> None:
        bounded = {"type": "int", "low": 1, "high": 2}
        cases = [
            ({"space": {"missing": bounded}}, "Invalid search path"),
            ({"space": {"trainer.seed": bounded}}, "Invalid search path"),
            (
                {"space": {"optimizer.lr": {"type": "float", "low": 2, "high": 1}}},
                "Invalid distribution",
            ),
            (
                {"space": {"optimizer.lr": {"type": "categorical", "choices": []}}},
                "Invalid distribution",
            ),
            ({"n_trials": 0}, "n_trials must be a positive integer"),
            ({"n_trials": True}, "n_trials must be a positive integer"),
            ({"direction": "up"}, "Invalid validation direction"),
            ({"validation_split": "test"}, "Invalid validation split"),
            ({"validation_split": "unknown"}, "Unknown split"),
            ({"final_splits": ("unknown",)}, "Unknown split"),
            ({"final_splits": ("test", "test")}, "Duplicate split"),
            ({"metric": "missing"}, "Unknown validation metric"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                output = self.data_root / "rejected"
                settings: dict[str, Any] = {
                    "space": {},
                    "metric": "MulticlassAccuracy",
                    "direction": "maximize",
                    "n_trials": 1,
                    "output_dir": output,
                }
                settings.update(overrides)
                experiment = OptunaExperiment(
                    self.training_recipe(), self.evaluation_recipe(), **settings
                )
                with (
                    patch.object(TrainExperiment, "fit") as fit,
                    patch("src.experiments.tuning.evaluate") as final,
                    self.assertRaisesRegex(ValueError, message),
                ):
                    experiment.run()
                fit.assert_not_called()
                final.assert_not_called()
                self.assertFalse(output.exists())
                self.assertFalse((self.data_root / "data").exists())

    @staticmethod
    def training_recipe(*overrides: str) -> DictConfig:
        return compose(
            "baseline",
            overrides=[
                "datasets=example_onebatchtest",
                "trainer.device=cpu",
                "trainer.n_epochs=1",
                "trainer.epoch_len=1",
                "writer.mode=disabled",
                "dataloader.num_workers=0",
                *overrides,
            ],
        )

    @staticmethod
    def evaluation_recipe() -> DictConfig:
        return compose(
            "inference", overrides=["inferencer.device=cpu", "dataloader.num_workers=0"]
        )

    def setUp(self) -> None:
        data = TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.data_root = Path(data.name)
        root_patch = patch("src.datasets.example.ROOT_PATH", self.data_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        if not GlobalHydra.instance().is_initialized():
            context = initialize_config_dir(
                config_dir=str(ROOT_PATH / "configs"), version_base=None
            )
            self.addCleanup(context.__exit__, None, None, None)
