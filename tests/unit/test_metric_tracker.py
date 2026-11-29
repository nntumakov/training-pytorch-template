import unittest
from math import isnan
from unittest.mock import patch

import torch
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy

from src.metrics import BaseMetric, ExampleMetric, MetricValue
from src.metrics.tracker import MetricTracker


class MetricTrackerTest(unittest.TestCase):
    def test_macro_accuracy_uses_all_samples_and_resets_between_partitions(
        self,
    ) -> None:
        metric = ExampleMetric(MulticlassAccuracy(num_classes=2), "cpu", "accuracy")
        tracker = MetricTracker(metrics=[metric])
        tracker.update_batch(
            {
                "logits": torch.tensor([[1.0, 0.0]] * 10),
                "labels": torch.tensor([0] * 9 + [1]),
            }
        )
        tracker.update_batch(
            {
                "logits": torch.tensor([[0.0, 1.0]] * 5),
                "labels": torch.tensor([0] + [1] * 4),
            }
        )
        self.assertAlmostEqual(tracker.result()["accuracy"], 0.85, places=6)

        tracker.reset()
        tracker.update_batch(
            {"logits": torch.tensor([[1.0, 0.0]]), "labels": torch.tensor([1])}
        )
        self.assertEqual(tracker.result()["accuracy"], 0)

    def test_scalar_and_batch_reductions_and_snapshot_order(self) -> None:
        tracker = MetricTracker("loss", "unset", metrics=(ReportedMetric("batch"),))
        tracker.update("loss", 1.0, n=2)
        tracker.update_batch({"value": torch.ones(2)})
        tracker.update("loss", torch.tensor(3.0))
        tracker.update_batch({"value": torch.full((1,), 3.0)})
        expected = {"loss": 5 / 3, "unset": 0.0, "batch": 2.0}
        self.assertEqual(tracker.keys(), tuple(expected))
        self.assertEqual(tracker.result(), expected)
        snapshot = tracker.result()
        self.assertEqual(snapshot, expected)
        tracker.update("loss", 9.0)
        self.assertEqual(snapshot, expected)
        self.assertNotEqual(tracker.result(), expected)
        tracker.reset()
        self.assertEqual(tracker.result(), dict.fromkeys(expected, 0.0))
        self.assertEqual(MetricTracker().result(), {})

    def test_invalid_updates_do_not_change_state(self) -> None:
        metric = ExampleMetric(MulticlassAccuracy(num_classes=2), "cpu", "accuracy")
        tracker = MetricTracker("loss", metrics=(metric,))
        tracker.update("loss", 2.0)
        expected = tracker.result()
        with self.assertRaises(KeyError):
            tracker.update("unknown", 9.0)
        with self.assertRaises(KeyError):
            tracker.avg("unknown")
        for weight in (0, -1, True):
            with self.assertRaises(ValueError):
                tracker.update("loss", 9.0, n=weight)
        with self.assertRaises(ValueError):
            tracker.update("loss", torch.zeros(2))
        with self.assertRaises(ValueError):
            tracker.update("accuracy", 1.0)
        with patch.object(metric, "reset") as reset:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                MetricTracker("accuracy", metrics=(metric,))
        reset.assert_not_called()
        self.assertEqual(tracker.result(), expected)
        tracker.update("loss", float("nan"))
        self.assertTrue(isnan(tracker.avg("loss")))


class ReportedMetric(BaseMetric):
    def __call__(self, value: Tensor, **batch: object) -> MetricValue:
        return value.mean()
