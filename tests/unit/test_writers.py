import sys
import unittest
from logging import getLogger
from unittest.mock import Mock, call, patch

from src.logger import BaseWriter, CometMLWriter, WandBWriter


class WriterTest(unittest.TestCase):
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
                    )
                constructor = getattr(sdk, name)
                self.assertEqual(constructor.call_count, 1)
                assert constructor.call_args is not None
                self.assertEqual(
                    constructor.call_args.kwargs["experiment_key"], "existing-id"
                )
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
