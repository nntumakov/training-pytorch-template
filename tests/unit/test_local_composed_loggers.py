import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch
from matplotlib.figure import Figure
from pandas import DataFrame
from PIL import Image

from src.logger import BaseWriter, ComposedLogger, LocalLogger
from tests.support import RecordingWriter


class LoggerCompositionTest(unittest.TestCase):
    def test_local_logger_persists_public_events_under_bound_directory(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            writer = LocalLogger()
            writer.bind_output(root)
            writer.set_step(2, "val")
            writer.add_scalars({"loss": 0.25, "invalid": float("nan")})
            writer.add_json("plots/history", [{"epoch": 2}])
            figure = Figure()
            figure.subplots().plot([1, 2], [0.5, 0.25])
            writer.add_plot("plots/loss", figure)
            writer.add_image("sample", torch.zeros(3, 2, 2))
            writer.add_audio("signal", torch.tensor([[0.0, 0.5, -0.5]]), 8000)
            writer.add_histogram("distribution", torch.tensor([0.0, 1.0]), bins=2)
            writer.add_text("note", "validation result")
            writer.add_table("examples", DataFrame({"label": [1]}))
            writer.add_embedding("codes", torch.ones(2, 3))
            source = root.parent / "candidate.pth"
            source.write_bytes(b"checkpoint contents")
            writer.add_checkpoint(str(source), str(root.parent))
            writer.close()

            event = json.loads((root / "metrics.jsonl").read_text())
            self.assertEqual(
                event,
                {
                    "step": 2,
                    "phase": "val",
                    "scalars": {"loss_val": 0.25, "invalid_val": None},
                },
            )
            self.assertEqual(
                json.loads((root / "plots/history.json").read_text()), [{"epoch": 2}]
            )
            for path in (root / "plots/loss.png", root / "media/2/sample_val.png"):
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
            media = root / "media/2"
            with wave.open(str(media / "signal_val.wav")) as wav:
                self.assertEqual(
                    (wav.getnframes(), wav.getnchannels(), wav.getframerate()),
                    (3, 1, 8000),
                )
            self.assertEqual(
                json.loads((media / "distribution_val.json").read_text())["counts"],
                [1, 1],
            )
            self.assertEqual((media / "note_val.txt").read_text(), "validation result")
            self.assertEqual(
                (media / "examples_val.csv").read_text().splitlines(), ["label", "1"]
            )
            np.testing.assert_array_equal(
                np.load(media / "codes_val.npy"), np.ones((2, 3))
            )
            self.assertEqual(
                (root / "checkpoints/candidate.pth").read_bytes(), source.read_bytes()
            )
            with self.assertRaises(ValueError):
                writer.add_json("../outside", {})

    def test_composition_sends_events_to_both_destinations(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            remote = Mock(spec=BaseWriter)
            writer = ComposedLogger(writers=[LocalLogger(), remote, remote])
            writer.bind_output(root)
            writer.set_step(5, "validation")
            writer.add_scalar("accuracy", 0.75)
            writer.add_json("study", {"best_trial": 0})
            figure = Figure()
            writer.add_plot("plots/objective", figure)
            writer.close()
            writer.close()

            remote.set_step.assert_called_once_with(5, "validation")
            remote.add_scalar.assert_called_once_with("accuracy", 0.75)
            remote.add_json.assert_called_once_with("study", {"best_trial": 0})
            remote.add_plot.assert_called_once_with("plots/objective", figure)
            remote.close.assert_called_once_with()
            self.assertTrue((root / "plots/objective.png").is_file())
            self.assertTrue((root / "study.json").is_file())
            with self.assertRaisesRegex(RuntimeError, "closed"):
                writer.add_scalar("accuracy", 1.0)

    def test_failed_child_does_not_prevent_dispatch_or_cleanup(self) -> None:
        failed, healthy = Mock(spec=BaseWriter), RecordingWriter()
        failed.add_scalar.side_effect = RuntimeError("dispatch")
        failed.close.side_effect = RuntimeError("cleanup")
        writer = ComposedLogger(writers=[failed, healthy])
        with self.assertRaisesRegex(RuntimeError, "dispatch"):
            writer.add_scalar("loss", 0.5)
        self.assertEqual(healthy.scalars, [("loss", 0.5)])
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            writer.close()
        self.assertEqual(healthy.closed, 1)

    def test_nested_composition_operates_on_shared_writers_once(self) -> None:
        lifecycle = []
        shared, second = Mock(spec=BaseWriter), Mock(spec=BaseWriter)
        shared.bind_output.side_effect = lambda path: lifecycle.append("bind shared")
        second.bind_output.side_effect = lambda path: lifecycle.append("bind second")
        shared.close.side_effect = lambda: lifecycle.append("close shared")
        second.close.side_effect = lambda: lifecycle.append("close second")
        nested = ComposedLogger(shared, second)
        writer = ComposedLogger(nested, shared)
        directory = Path.cwd()
        writer.bind_output(directory)
        writer.set_step(3, "validation")
        self.assertEqual((nested.step, nested.mode), (3, "validation"))
        writer.add_scalar("loss", 0.5)
        writer.mark_failed(interrupted=True)
        writer.close()
        nested.close()

        shared.bind_output.assert_called_once_with(directory)
        shared.set_step.assert_called_once_with(3, "validation")
        shared.add_scalar.assert_called_once_with("loss", 0.5)
        shared.mark_failed.assert_called_once_with(interrupted=True)
        shared.close.assert_called_once_with()
        self.assertEqual(
            lifecycle, ["bind shared", "bind second", "close second", "close shared"]
        )

    def test_partial_construction_closes_opened_children(self) -> None:
        opened = RecordingWriter()
        broken = Mock(side_effect=RuntimeError("setup"))
        with self.assertRaisesRegex(RuntimeError, "setup"):
            ComposedLogger(writers=[opened, broken])
        self.assertEqual(opened.closed, 1)
