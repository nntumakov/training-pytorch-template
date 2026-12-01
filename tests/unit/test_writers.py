import sys
import unittest
from logging import getLogger
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from src.logger import BaseWriter, CometMLWriter, WandBWriter
from src.logger.runtime import writer_session
from tests.support import RecordingWriter


class WriterTest(unittest.TestCase):
    def test_wandb_reports_failed_and_interrupted_sessions(self) -> None:
        logger = getLogger(__name__)
        for exception, exit_code in ((ValueError, 1), (KeyboardInterrupt, 130)):
            with self.subTest(exception=exception):
                sdk = Mock()
                with patch.dict(sys.modules, {"wandb": sdk}):
                    writer = WandBWriter(logger, {}, "test", mode="offline")
                with self.assertRaises(exception), writer_session(writer, logger):
                    raise exception()
                sdk.init.return_value.finish.assert_called_once_with(
                    exit_code=exit_code
                )

    def test_builtin_writers_share_phase_timing_and_media_preparation(self) -> None:
        logger = getLogger(__name__)
        wandb, comet = Mock(), Mock()
        with patch.dict(sys.modules, {"wandb": wandb, "comet_ml": comet}):
            w = WandBWriter(logger, {}, "test", mode="offline")
            c = CometMLWriter(logger, {"trainer": {}}, "test", mode="offline")
        run, experiment = wandb.init.return_value, comet.OfflineExperiment.return_value
        audio = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        for writer in (w, c):
            with patch("src.logger.abstract.monotonic", side_effect=[0.0, 2.0, 2.0]):
                writer.set_step(0)
                writer.set_step(4, "val")
                writer.set_step(4, "val")
            writer.add_scalars({"loss": 0.5, "accuracy": 0.75})
            writer.add_images(["first", "second"], [Path("a.png"), Path("b.png")])
            writer.add_audio("audio", audio, sample_rate=16_000)
            writer.add_text("note", "hello")
            with self.assertRaises(ValueError):
                writer.add_images(["only"], [Path("a.png"), Path("b.png")])

        scalar_calls = [
            call({"steps_per_sec_val": 2.0}, step=4),
            call({"loss_val": 0.5, "accuracy_val": 0.75}, step=4),
        ]
        self.assertEqual(run.log.call_args_list[:2], scalar_calls)
        self.assertEqual(experiment.log_metrics.call_args_list, scalar_calls)
        self.assertEqual(wandb.Image.call_args_list, [call("a.png"), call("b.png")])
        self.assertEqual(
            experiment.log_image.call_args_list,
            [
                call(image_data="a.png", name="first_val", step=4),
                call(image_data="b.png", name="second_val", step=4),
            ],
        )
        np.testing.assert_array_equal(
            wandb.Audio.call_args.args[0], audio.detach().numpy().T
        )
        np.testing.assert_array_equal(
            experiment.log_audio.call_args.kwargs["audio_data"],
            audio.detach().numpy().T,
        )
        self.assertEqual(
            experiment.log_audio.call_args.kwargs["file_name"], "audio_val"
        )
        run.log.assert_any_call({"note_val": wandb.Html.return_value}, step=4)
        experiment.log_text.assert_called_once_with(
            text="hello", step=4, metadata={"name": "note_val"}
        )

    def test_bulk_scalars_reuse_legacy_custom_writer(self) -> None:
        writer = RecordingWriter()
        writer.add_scalars({"loss": 0.5, "accuracy": 0.75})
        self.assertEqual(writer.scalars, [("loss", 0.5), ("accuracy", 0.75)])

    def test_disabled_writer_leaves_active_wandb_run_alone(self) -> None:
        with patch("wandb.init") as init:
            writer = WandBWriter(getLogger(__name__), {}, "test", mode="disabled")
            writer.set_step(1)
            writer.add_scalar("loss", 1.0)
            writer.close()
        init.assert_not_called()

    def test_wandb_delegates_writes_and_close(self) -> None:
        run = Mock()
        with patch("wandb.init", return_value=run):
            writer = WandBWriter(getLogger(__name__), {}, "test", mode="offline")
        writer.set_step(0, mode="val")
        writer.add_scalar(scalar_name="loss", scalar=0.5)
        writer.add_scalars({"best": 1.0})
        writer.add_checkpoint(checkpoint_path="saved/run/model.pth", save_dir="saved")
        writer.close()

        self.assertIsInstance(writer, BaseWriter)
        run.log.assert_has_calls(
            [call({"loss_val": 0.5}, step=0), call({"best_val": 1.0}, step=0)]
        )
        run.save.assert_called_once_with("saved/run/model.pth", base_path="saved")
        run.finish.assert_called_once_with()

    def test_comet_delegates_writes_and_close(self) -> None:
        experiment = Mock()
        with (
            patch("comet_ml.login") as login,
            patch("comet_ml.Experiment", return_value=experiment),
        ):
            writer = CometMLWriter(getLogger(__name__), {"trainer": {}}, "test")
        writer.set_step(0, mode="val")
        writer.add_scalar(scalar_name="loss", scalar=0.5)
        writer.add_scalars({"best": 1.0})
        writer.add_checkpoint(checkpoint_path="saved/run/model.pth", save_dir="saved")
        writer.close()

        self.assertIsInstance(writer, BaseWriter)
        login.assert_called_once_with()
        experiment.log_metrics.assert_has_calls(
            [call({"loss_val": 0.5}, step=0), call({"best_val": 1.0}, step=0)]
        )
        experiment.log_model.assert_called_once_with(
            name="checkpoints", file_or_folder="saved/run/model.pth", overwrite=True
        )
        experiment.end.assert_called_once_with()

    def test_comet_standalone_inference_has_no_trainer_config(self) -> None:
        sdk = Mock()
        with patch.dict(sys.modules, {"comet_ml": sdk}):
            writer = CometMLWriter(
                getLogger(__name__), {"inferencer": {}}, "test", mode="offline"
            )
            writer.set_step(1, "test")
            writer.add_scalar("score", 0.75)
            writer.close()
        sdk.OfflineExperiment.return_value.log_metrics.assert_called_once_with(
            {"score_test": 0.75}, step=1
        )
        sdk.OfflineExperiment.return_value.end.assert_called_once_with()

    def test_comet_selects_constructors_and_logs_in_only_online(self) -> None:
        for mode, resume, name in (
            ("online", False, "Experiment"),
            ("online", True, "ExistingExperiment"),
            ("offline", False, "OfflineExperiment"),
            ("offline", True, "ExistingOfflineExperiment"),
        ):
            with self.subTest(mode=mode, resume=resume):
                sdk = Mock()
                with patch.dict(sys.modules, {"comet_ml": sdk}):
                    writer = CometMLWriter(
                        getLogger(__name__),
                        {"trainer": {"resume_from": "epoch.pth" if resume else None}},
                        "test",
                        run_id="existing-id",
                        mode=mode,
                        log_code=False,
                        log_graph=True,
                        auto_param_logging=False,
                        auto_metric_logging=True,
                    )
                constructor = getattr(sdk, name)
                self.assertEqual(constructor.call_count, 1)
                assert constructor.call_args is not None
                self.assertEqual(
                    constructor.call_args.kwargs["experiment_key"], "existing-id"
                )
                self.assertFalse(constructor.call_args.kwargs["log_code"])
                self.assertTrue(constructor.call_args.kwargs["log_graph"])
                self.assertFalse(constructor.call_args.kwargs["auto_param_logging"])
                self.assertTrue(constructor.call_args.kwargs["auto_metric_logging"])
                self.assertEqual(sdk.login.call_count, int(mode == "online"))
                writer.close()
                constructor.return_value.end.assert_called_once_with()

    def test_comet_rolls_back_metadata_failure_and_preserves_it(self) -> None:
        for method in ("set_name", "log_parameters"):
            for cleanup_fails in (False, True):
                with self.subTest(method=method, cleanup_fails=cleanup_fails):
                    sdk = Mock()
                    experiment = sdk.Experiment.return_value
                    failure = ValueError(method)
                    getattr(experiment, method).side_effect = failure
                    logger = Mock()
                    if cleanup_fails:
                        experiment.end.side_effect = RuntimeError("cleanup")
                    with (
                        patch.dict(sys.modules, {"comet_ml": sdk}),
                        self.assertRaises(ValueError) as caught,
                    ):
                        CometMLWriter(logger, {"trainer": {}}, "test", run_name="run")
                    self.assertIs(caught.exception, failure)
                    experiment.end.assert_called_once_with()
                    self.assertEqual(logger.exception.call_count, int(cleanup_fails))

    def test_missing_comet_sdk_has_actionable_error(self) -> None:
        with (
            patch.dict(sys.modules, {"comet_ml": None}),
            self.assertRaisesRegex(ImportError, "Install comet-ml"),
        ):
            CometMLWriter(getLogger(__name__), {}, "test")
