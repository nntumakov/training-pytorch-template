import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.experiments import OptunaExperiment, TrainExperiment
from src.experiments.evaluation import evaluate, flatten_metrics
from src.utils.io import ROOT_PATH, read_json


class CLIWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.cli = root / "cli"
        self.python = root / "python"
        self.python.mkdir()
        for directory in ("configs", "src"):
            shutil.copytree(
                ROOT_PATH / directory,
                self.cli / directory,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        for script in ("train.py", "inference.py", "tune.py"):
            shutil.copy2(ROOT_PATH / script, self.cli)
        (self.cli / "tests").mkdir()
        (self.cli / "tests/__init__.py").touch()
        shutil.copy2(ROOT_PATH / "tests/support.py", self.cli / "tests")

        self.run_process("git", "init", "--quiet")
        self.marker = self.cli / "fixture.txt"
        self.marker.write_text("initial fixture\n")
        self.commit_fixture("Initial fixture")
        context = initialize_config_dir(
            config_dir=str(self.cli / "configs"), version_base=None
        )
        self.addCleanup(context.__exit__, None, None, None)
        data_root = patch("src.datasets.example.ROOT_PATH", self.python)
        data_root.start()
        self.addCleanup(data_root.stop)
        git_root = patch("src.utils.init.ROOT_PATH", self.cli)
        git_root.start()
        self.addCleanup(git_root.stop)

    def commit_fixture(self, message: str) -> None:
        self.run_process("git", "add", self.marker.name)
        self.run_process(
            "git",
            "-c",
            "user.name=CPU Test",
            "-c",
            "user.email=cpu-test@example.invalid",
            "commit",
            "--quiet",
            "--no-gpg-sign",
            "-m",
            message,
        )

    def run_process(self, *command: str, success: bool = True) -> str:
        try:
            completed = subprocess.run(
                command,
                cwd=self.cli,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "HYDRA_FULL_ERROR": "1",
                },
                capture_output=True,
                text=True,
                timeout=90,
            )
        except subprocess.TimeoutExpired as error:
            self.fail(f"{error}\nstdout:\n{error.stdout}\nstderr:\n{error.stderr}")
        self.assertEqual(
            completed.returncode == 0,
            success,
            f"{command!r}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        return completed.stdout if success else completed.stdout + completed.stderr

    def run_cli(self, script: str, run_name: str, *overrides: str) -> dict[str, float]:
        hydra_dir = self.cli / "hydra" / run_name
        output = self.run_process(
            sys.executable,
            script,
            f"hydra.run.dir={hydra_dir}",
            *overrides,
        )
        self.assertTrue((hydra_dir / ".hydra" / "config.yaml").is_file())
        return {
            name: float(value)
            for name, value in re.findall(
                r"^([\w.]+): ([-+\d.eE]+)$", output, re.MULTILINE
            )
        }

    def test_train_resume_and_inference_match_python(self) -> None:
        preset = compose("tuning")
        cli_dir = self.cli / "saved" / "parity"
        python_dir = self.python / "saved" / "parity"
        overrides = [*preset.base_overrides, "writer.run_name=parity"]
        snapshot_names = ("config.yaml", "git_commit.txt", "git_diff.patch")
        original_snapshot = {}
        run_id = None
        for epoch, resume in (
            (1, []),
            (2, ["trainer.n_epochs=2", "trainer.resume_from=checkpoint-epoch1.pth"]),
        ):
            with self.subTest(epoch=epoch):
                if epoch == 2:
                    self.commit_fixture("Record the tracked first-run change")
                self.marker.write_text(f"tracked change for epoch {epoch}\n")
                revision = self.run_process("git", "rev-parse", "HEAD").encode()
                patch_contents = self.run_process("git", "diff", "HEAD").encode()
                self.assertIn(
                    f"+tracked change for epoch {epoch}".encode(), patch_contents
                )
                scores = self.run_cli("train.py", f"train-{epoch}", *overrides, *resume)
                experiment = TrainExperiment(
                    compose("baseline", overrides=[*overrides, *resume]),
                    output_dir=python_dir,
                )
                result = experiment.run()
                self.assertEqual(scores, result.metrics)
                self.assertIn("val_MulticlassAccuracy", scores)

                filename = f"checkpoint-epoch{epoch}.pth"
                cli_state = self.checkpoint(cli_dir / filename)
                python_state = self.checkpoint(python_dir / filename)
                for state in (cli_state, python_state):
                    self.assertEqual(state["epoch"], epoch)
                    self.assertTrue(state["optimizer"]["state"])
                    self.assertEqual(state["lr_scheduler"]["last_epoch"], epoch)
                    self.assertEqual(state["lr_scheduler"]["_step_count"], epoch + 1)
                    for group in state["optimizer"]["param_groups"]:
                        self.assertAlmostEqual(
                            group["lr"], 0.0003 * 0.9**epoch, places=12
                        )
                    for parameter in state["optimizer"]["state"].values():
                        self.assertEqual(parameter["step"].item(), epoch)
                torch.testing.assert_close(
                    cli_state["state_dict"], python_state["state_dict"], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    self.checkpoint(cli_dir / "model_best.pth")["state_dict"],
                    result.model.state_dict(),
                    rtol=0,
                    atol=0,
                )
                if epoch == 1:
                    snapshot = cli_dir
                    original_snapshot = {
                        name: (cli_dir / name).read_bytes() for name in snapshot_names
                    }
                    run_id = cli_state["config"].writer.run_id
                else:
                    (snapshot,) = tuple(cli_dir.glob("resume-*"))
                    self.assertEqual(
                        {
                            name: (cli_dir / name).read_bytes()
                            for name in snapshot_names
                        },
                        original_snapshot,
                    )
                    self.assertNotEqual(revision, original_snapshot["git_commit.txt"])
                self.assertEqual((snapshot / "git_commit.txt").read_bytes(), revision)
                self.assertEqual(
                    (snapshot / "git_diff.patch").read_bytes(), patch_contents
                )
                self.assertEqual(
                    OmegaConf.load(snapshot / "config.yaml").writer.run_id, run_id
                )
                self.assertEqual(cli_state["config"].writer.run_id, run_id)

        eval_overrides = [*preset.evaluation_overrides, "inferencer.splits=[test]"]
        scores = self.run_cli(
            "inference.py",
            "inference",
            *eval_overrides,
            f"inferencer.from_pretrained={cli_dir / 'model_best.pth'}",
            "inferencer.save_path=parity",
        )
        cli_predictions = self.cli / "data" / "saved" / "parity"
        python_predictions = self.python / "predictions"
        evaluation = compose(
            "inference",
            overrides=[
                *eval_overrides,
                f"inferencer.from_pretrained={python_dir / 'model_best.pth'}",
            ],
        )
        self.assertEqual(
            scores, flatten_metrics(evaluate(evaluation, output_dir=python_predictions))
        )
        self.assertIn("test_MulticlassAccuracy2.0", scores)
        self.assertEqual({part.name for part in cli_predictions.iterdir()}, {"test"})
        self.assertEqual(
            {path.name for path in (cli_predictions / "test").iterdir()},
            {f"output_{index}.pth" for index in range(15)},
        )
        samples = read_json(self.cli / "data" / "example" / "test" / "index.json")
        for index, sample in enumerate(samples):
            self.assertTrue(Path(sample["path"]).is_relative_to(self.cli / "data"))
            name = f"output_{index}.pth"
            cli_output = torch.load(cli_predictions / "test" / name, weights_only=True)
            python_output = torch.load(
                python_predictions / "test" / name, weights_only=True
            )
            torch.testing.assert_close(cli_output, python_output)
            self.assertEqual(cli_output["label"].item(), sample["label"])

    def test_default_concat_recipe_runs_three_updates_and_all_validation_examples(
        self,
    ) -> None:
        metrics = self.cli / "configs/metrics"
        (metrics / "audited.yaml").write_text(
            (metrics / "example.yaml").read_text()
            + "  - _target_: tests.support.ObservationCount\n"
        )
        scores = self.run_cli(
            "train.py",
            "concat",
            "trainer.device=cpu",
            "trainer.n_epochs=1",
            "trainer.epoch_len=null",
            "lr_scheduler.step_size=1",
            "dataloader.batch_size=10",
            "dataloader.num_workers=0",
            "writer.mode=disabled",
            "writer.run_name=concat",
            "metrics=audited",
        )
        self.assertEqual(scores["val_observations"], 15.0)
        self.assertIn(
            "'val_observations': 15.0",
            (self.cli / "saved/concat/info.log").read_text(),
        )
        data_root = self.cli / "data/example"
        for split, count in (("train15", 15), ("train20", 20), ("val", 15)):
            self.assertEqual(len(read_json(data_root / split / "index.json")), count)
        self.assertFalse((data_root / "test").exists())
        model_path = self.cli / "saved/concat/model_best.pth"
        state = self.checkpoint(self.cli / "saved/concat/checkpoint-epoch1.pth")
        self.assertEqual(state["lr_scheduler"]["last_epoch"], 3)
        self.assertTrue(state["optimizer"]["state"])
        for parameter in state["optimizer"]["state"].values():
            self.assertEqual(parameter["step"].item(), 3)
        metrics = self.run_cli(
            "inference.py",
            "concat-test",
            "inferencer.device=cpu",
            "inferencer.splits=[test]",
            "inferencer.save_path=null",
            f"inferencer.from_pretrained={model_path}",
            "dataloader.num_workers=0",
        )
        self.assertEqual(
            set(metrics), {"test_MulticlassAccuracy", "test_MulticlassAccuracy2.0"}
        )
        self.assertEqual(len(read_json(data_root / "test/index.json")), 15)

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_tuning_matches_python_selection_and_metrics(self) -> None:
        cli_study = self.cli / "saved" / "tuning"
        python_study = self.python / "study"
        scores = self.run_cli("tune.py", "tune")
        preset = compose("tuning")
        experiment = OptunaExperiment(
            compose(preset.base_config, overrides=list(preset.base_overrides)),
            compose(
                preset.evaluation_config, overrides=list(preset.evaluation_overrides)
            ),
            space=preset.space,
            metric=preset.metric,
            direction=preset.direction,
            n_trials=preset.n_trials,
            sampler_seed=preset.sampler_seed,
            validation_split=preset.validation_split,
            final_splits=tuple(preset.final_splits),
            output_dir=python_study,
        )
        result = experiment.run()
        self.assertEqual(scores, result.metrics)
        self.assertEqual(
            set(scores), {"test_MulticlassAccuracy", "test_MulticlassAccuracy2.0"}
        )
        cli_history = read_json(cli_study / "study.json")
        python_history = read_json(python_study / "study.json")
        self.assertEqual(cli_history["best_trial"], python_history["best_trial"])
        self.assertEqual(len(cli_history["trials"]), preset.n_trials)
        for cli_trial, python_trial in zip(
            cli_history["trials"], python_history["trials"], strict=True
        ):
            cli_checkpoint = Path(cli_trial["checkpoint"])
            python_checkpoint = Path(python_trial["checkpoint"])
            self.assertEqual(
                cli_checkpoint.relative_to(cli_study),
                python_checkpoint.relative_to(python_study),
            )
            self.assertEqual(
                {key: value for key, value in cli_trial.items() if key != "checkpoint"},
                {
                    key: value
                    for key, value in python_trial.items()
                    if key != "checkpoint"
                },
            )
            self.assertEqual(cli_trial["status"], "complete")
            for study, checkpoint, trial in (
                (cli_study, cli_checkpoint, cli_trial),
                (python_study, python_checkpoint, python_trial),
            ):
                self.assertEqual(checkpoint.parent, study / f"trial-{trial['number']}")
                state = self.checkpoint(checkpoint)
                saved_config = OmegaConf.load(checkpoint.parent / "config.yaml")
                expected_monitor = f"max {preset.validation_split}_{preset.metric}"
                self.assertEqual(saved_config.trainer.monitor, expected_monitor)
                self.assertEqual(state["config"].trainer.monitor, expected_monitor)
                self.assertEqual(state["monitor_best"], trial["score"])
                for key, value in trial["params"].items():
                    self.assertEqual(OmegaConf.select(saved_config, key), value)
                    self.assertEqual(OmegaConf.select(state["config"], key), value)
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(state["lr_scheduler"]["last_epoch"], 1)
                self.assertTrue(state["optimizer"]["state"])
                for parameter in state["optimizer"]["state"].values():
                    self.assertEqual(parameter["step"].item(), 1)
            if cli_trial["number"] == cli_history["best_trial"]:
                torch.testing.assert_close(
                    self.checkpoint(cli_checkpoint)["state_dict"],
                    result.model.state_dict(),
                    rtol=0,
                    atol=0,
                )
        self.assertTrue((self.cli / "data/example/smoke-train/index.json").is_file())
        winner = max(cli_history["trials"], key=lambda trial: trial["score"])
        self.assertEqual(cli_history["best_trial"], winner["number"])

    @unittest.skipUnless(find_spec("optuna"), "requires the tuning extra")
    def test_tuning_cli_failure_leaves_journal_without_opening_held_out_data(
        self,
    ) -> None:
        preset = compose("tuning")
        overrides = json.dumps([*preset.base_overrides, "datasets.val.limit=0"])
        diagnostics = self.run_process(
            sys.executable,
            "tune.py",
            f"hydra.run.dir={self.cli / 'hydra/failing-study'}",
            f"base_overrides={overrides}",
            success=False,
        )
        self.assertIn("No eligible trial produced a fitted model", diagnostics)
        self.assertNotIn("Winner:", diagnostics)
        history = read_json(self.cli / "saved/tuning/study.json")
        self.assertIsNone(history["best_trial"])
        self.assertEqual(len(history["trials"]), preset.n_trials)
        for trial in history["trials"]:
            self.assertEqual(trial["status"], "failed")
            self.assertIn("contains no batches", trial["error"])
            self.assertIsNone(trial["score"])
        self.assertFalse((self.cli / "data/example/test").exists())

    @staticmethod
    def checkpoint(path: Path) -> dict[str, Any]:
        return torch.load(path, map_location="cpu", weights_only=False)
