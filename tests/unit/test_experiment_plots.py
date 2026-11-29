import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.experiments.plots import log_objective_plot
from src.logger import LocalLogger


class ObjectivePlotTest(unittest.TestCase):
    def test_running_best_uses_direction_and_keeps_trial_numbers(self) -> None:
        scores = [(0, 0.7), (2, 0.5), (3, 0.8)]
        for minimize, best in (
            (True, [(0, 0.7), (2, 0.5), (3, 0.5)]),
            (False, [(0, 0.7), (2, 0.7), (3, 0.8)]),
        ):
            with (
                self.subTest(minimize=minimize),
                TemporaryDirectory() as directory,
                patch("src.experiments.plots._draw_series") as draw,
            ):
                log_objective_plot(
                    LocalLogger(directory=Path(directory)),
                    scores,
                    metric="val_score",
                    minimize=minimize,
                )
                draw.assert_called_once()
                assert draw.call_args is not None
                self.assertEqual(
                    draw.call_args.args[1],
                    {"Completed trial": scores, "Best so far": best},
                )
