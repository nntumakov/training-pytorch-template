import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import MulticlassAccuracy

from src.datasets.utils.collate import Batch
from src.metrics import ExampleMetric
from src.metrics.tracker import BaseMetricTracker, MetricTracker
from src.trainer import BaseInferencer, Inferencer
from tests.support import IndexedExamples, RecordingWriter


class IdentityClassifier(nn.Module):
    def forward(self, data_object: Tensor, **batch: object) -> dict[str, Tensor]:
        return {"logits": data_object}


class KnownPredictions(Dataset[dict[str, Tensor]]):
    def __init__(self, predictions: list[int], labels: list[int]) -> None:
        self.examples = list(zip(predictions, labels, strict=True))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        predicted, label = self.examples[index]
        return {
            "data_object": nn.functional.one_hot(torch.tensor(predicted), 2).float(),
            "labels": torch.tensor(label),
        }


class InferenceExportTest(unittest.TestCase):
    def test_repeated_export_prunes_only_surplus_numbered_predictions(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            writer = RecordingWriter()
            long = DataLoader(KnownPredictions([0, 1, 0], [0, 1, 0]), batch_size=1)
            short = DataLoader(KnownPredictions([1], [1]), batch_size=1)
            empty = DataLoader(KnownPredictions([], []), batch_size=1)
            runner = Inferencer(
                model=IdentityClassifier(),
                config=OmegaConf.create(
                    {"inferencer": {"device_tensors": ["data_object", "labels"]}}
                ),
                device="cpu",
                dataloaders={"val": long, "test": short, "empty": empty},
                writer=writer,
                save_path=root,
                skip_model_load=True,
            )
            runner.run_inference(("val", "test"))
            self.assertEqual(writer.steps, [(3, "val"), (4, "test")])
            (root / "val" / "notes.txt").touch()
            runner.evaluation_dataloaders["val"] = short
            runner.run_inference(("val",))
            self.assertEqual(
                {path.name for path in (root / "val").iterdir()},
                {"notes.txt", "output_0.pth"},
            )
            self.assertTrue((root / "test" / "output_0.pth").is_file())
            with self.assertRaisesRegex(
                ValueError, "Inference split 'empty' contains no batches"
            ):
                runner.run_inference(("empty",))
            self.assertFalse((root / "empty").exists())

    def test_metric_moves_predictions_and_targets_to_the_metric_device(self) -> None:
        backend = Mock(device=torch.device("meta"))
        backend.to.return_value = backend
        metric = ExampleMetric(backend, "meta")
        batch = {"logits": torch.tensor([[1.0, 0.0]]), "labels": torch.tensor([0])}
        metric(**batch)
        metric.update(**batch)
        for call in (backend.call_args, backend.update.call_args):
            self.assertEqual(
                [value.device for value in call.args],
                [torch.device("meta"), torch.device("meta")],
            )

    def test_custom_inferencer_exports_without_classification_fields(self) -> None:
        class Signals(Dataset[Batch]):
            def __len__(self) -> int:
                return 3

            def __getitem__(self, index: int) -> Batch:
                return {"signal": torch.tensor(float(index + 1))}

        modes: list[tuple[bool, bool]] = []

        class Scale(nn.Module):
            def forward(self, signal: Tensor) -> Tensor:
                modes.append((self.training, torch.is_grad_enabled()))
                return signal * 2

        class SignalInferencer(BaseInferencer):
            def process_batch(
                self,
                batch_idx: int,
                batch: Batch,
                metrics: BaseMetricTracker | None,
                part: str,
                *,
                sample_offset: int | None = None,
            ) -> Batch:
                batch = self.prepare_batch(batch)
                estimates = self.model(batch["signal"])
                batch["estimate"] = estimates
                if metrics is not None:
                    metrics.update("mean", estimates.mean(), n=len(estimates))
                if self.save_path is not None:
                    assert sample_offset is not None
                    for index, estimate in enumerate(estimates, start=sample_offset):
                        torch.save(estimate, self.save_path / part / f"{index}.pth")
                return batch

            def _prediction_count(self, batch: Batch) -> int:
                return len(batch["estimate"])

        with TemporaryDirectory() as directory:
            output = Path(directory)
            loader = DataLoader(Signals(), batch_size=2)
            runner = SignalInferencer(
                model=Scale(),
                config=OmegaConf.create({"inferencer": {"device_tensors": ["signal"]}}),
                device="cpu",
                dataloaders={"val": loader, "test": loader},
                save_path=output,
                skip_model_load=True,
                evaluation_metrics=MetricTracker("mean"),
            )
            self.assertEqual(runner.run_inference(("test",)), {"test": {"mean": 4.0}})
            self.assertEqual(modes, [(False, False), (False, False)])
            self.assertEqual({path.name for path in output.iterdir()}, {"test"})
            predictions = [
                torch.load(path, weights_only=True).item()
                for path in sorted((output / "test").iterdir())
            ]
            self.assertEqual(predictions, [2.0, 4.0, 6.0])

    def test_inference_exports_a_short_last_batch_without_overwriting(self) -> None:
        examples = IndexedExamples()
        config = OmegaConf.create(
            {"inferencer": {"device_tensors": ["data_object", "labels"]}}
        )
        with TemporaryDirectory() as directory:
            output = Path(directory)
            runner = Inferencer(
                model=IdentityClassifier(),
                config=config,
                device="cpu",
                dataloaders={"test": DataLoader(examples, batch_size=10)},
                save_path=output,
                skip_model_load=True,
            )
            self.assertEqual(runner.run_inference(), {"test": {}})
            files = list((output / "test").glob("output_*.pth"))
            self.assertEqual(len(files), len(examples))
            for i in range(len(examples)):
                prediction = torch.load(
                    output / "test" / f"output_{i}.pth", weights_only=True
                )
                self.assertEqual(prediction["label"].item(), i)

    def test_two_uneven_partitions_match_known_predictions_and_macro_accuracy(
        self,
    ) -> None:
        fixtures = {
            "val": ([0, 1, 1], [0, 0, 1], 0.75),
            "test": ([1, 1, 0], [0, 1, 1], 0.25),
        }
        loaders = {
            split: DataLoader(KnownPredictions(predictions, labels), batch_size=2)
            for split, (predictions, labels, _) in fixtures.items()
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = Inferencer(
                model=IdentityClassifier(),
                config=OmegaConf.create(
                    {"inferencer": {"device_tensors": ["data_object", "labels"]}}
                ),
                device="cpu",
                dataloaders=loaders,
                metrics={
                    "inference": [
                        ExampleMetric(
                            MulticlassAccuracy(num_classes=2), "cpu", "accuracy"
                        )
                    ]
                },
                save_path=root,
                skip_model_load=True,
            )
            metrics = runner.run_inference()
            self.assertEqual(set(metrics), set(fixtures))
            for split, (predictions, labels, accuracy) in fixtures.items():
                self.assertEqual(metrics[split], {"accuracy": accuracy})
                expected = {f"output_{index}.pth" for index in range(len(labels))}
                self.assertEqual(
                    {path.name for path in (root / split).iterdir()}, expected
                )
                for index, (prediction, label) in enumerate(
                    zip(predictions, labels, strict=True)
                ):
                    saved = torch.load(
                        root / split / f"output_{index}.pth", weights_only=True
                    )
                    torch.testing.assert_close(
                        saved,
                        {
                            "pred_label": torch.tensor(prediction),
                            "label": torch.tensor(label),
                        },
                    )
