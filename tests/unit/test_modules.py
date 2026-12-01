import unittest
from collections.abc import Mapping
from logging import getLogger
from unittest.mock import Mock

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from src.datasets.utils.collate import Batch
from src.loss import BaseLoss, ExampleLoss
from src.metrics import MetricValue, PartitionMetric
from src.metrics.tracker import BaseMetricTracker, MetricTracker
from src.model import BaselineModel, BaseModel
from src.trainer import Inferencer, Trainer


class TokenModel(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2, 1, bias=False)

    def forward(self, tokens: Tensor, **batch: object) -> dict[str, Tensor]:
        return {"scores": self.projection(tokens)}


class RankingLoss(BaseLoss):
    def forward(
        self, scores: Tensor, relevance: Tensor, **batch: object
    ) -> dict[str, Tensor]:
        error = (scores - relevance).square().mean()
        return {"loss": error, "ranking_error": error}


class TokenDataset(Dataset[Batch]):
    def __getitem__(self, index: int) -> Batch:
        return {"tokens": torch.tensor([1.0, 2.0]), "relevance": torch.tensor([4.0])}

    def __len__(self) -> int:
        return 2


class RecordingTracker(BaseMetricTracker):
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.batches: list[Mapping[str, Tensor]] = []
        self.completed_partitions: list[int] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        self.metrics.clear()
        self.batches.clear()

    def update(self, key: str, value: MetricValue, n: int = 1) -> None:
        self.metrics[key] = float(value.item()) if isinstance(value, Tensor) else value

    def update_batch(self, batch: Mapping[str, Tensor]) -> None:
        self.batches.append(batch)

    def avg(self, key: str) -> float:
        return self.metrics[key]

    def keys(self) -> tuple[str, ...]:
        return tuple(self.metrics)

    def result(self) -> dict[str, float]:
        self.completed_partitions.append(len(self.batches))
        return {**super().result(), "batches": float(len(self.batches))}


class ComputeCounter(PartitionMetric):
    def __init__(self) -> None:
        super().__init__("counter")
        self.reads = 0

    def __call__(self, **batch: object) -> MetricValue:
        raise AssertionError("The batch callable was used for a partition metric")

    def update(self, **batch: object) -> None:
        pass

    def compute(self) -> float:
        self.reads += 1
        return float(self.reads)

    def reset(self) -> None:
        self.reads = 0


def build_trainer(
    model: TokenModel,
    writer: Mock,
    *,
    train_metrics: BaseMetricTracker | None = None,
    evaluation_metrics: BaseMetricTracker | None = None,
) -> Trainer:
    loader = DataLoader(TokenDataset(), batch_size=2)
    return Trainer(
        model=model,
        criterion=RankingLoss(),
        metrics={"train": (), "inference": ()},
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        lr_scheduler=None,
        config=OmegaConf.create(
            {
                "trainer": {"device_tensors": ["tokens", "relevance"]},
                "writer": {"loss_names": ["loss", "ranking_error"]},
            }
        ),
        device="cpu",
        dataloaders={"train": loader, "val": loader, "val_second": loader},
        logger=getLogger(__name__),
        writer=writer,
        train_metrics=train_metrics,
        evaluation_metrics=evaluation_metrics,
    )


class ModuleContractTest(unittest.TestCase):
    def test_criterion_tracks_pass_mode_and_preserves_validation_statistics(
        self,
    ) -> None:
        trainer = build_trainer(TokenModel(), Mock())
        modes: list[tuple[bool, bool, bool]] = []

        class ModeLoss(RankingLoss):
            def __init__(self) -> None:
                super().__init__()
                self.normalizer = nn.BatchNorm1d(1)

            def forward(
                self, scores: Tensor, relevance: Tensor, **batch: object
            ) -> dict[str, Tensor]:
                modes.append(
                    (self.training, trainer.model.training, torch.is_grad_enabled())
                )
                return super().forward(self.normalizer(scores), relevance, **batch)

        criterion = ModeLoss()
        trainer.criterion = criterion
        trainer.train_epoch(1)
        before = {key: value.clone() for key, value in criterion.state_dict().items()}
        trainer.validate(1)
        torch.testing.assert_close(criterion.state_dict(), before)
        trainer.train_epoch(2)
        self.assertEqual(
            modes,
            [
                (True, True, True),
                (False, False, False),
                (False, False, False),
                (True, True, True),
            ],
        )
        self.assertEqual(
            criterion.state_dict()["normalizer.num_batches_tracked"].item(), 2
        )

    def test_custom_fields_gradient_hooks_and_tracker_substitution(self) -> None:
        model = TokenModel().to(device="cpu", dtype=torch.float64)
        nn.init.zeros_(model.projection.weight)
        trainer = build_trainer(model, Mock())
        tracker = RecordingTracker()
        hook = Mock(return_value=None)
        with model.register_forward_hook(hook):
            result = trainer.process_batch(
                {
                    name: value.unsqueeze(0).double()
                    for name, value in TokenDataset()[0].items()
                },
                tracker,
            )
        hook.assert_called_once()
        self.assertEqual(result["loss"].ndim, 0)
        self.assertEqual(result["loss"].dtype, torch.float64)
        self.assertEqual(result["loss"].device.type, "cpu")
        grad = model.projection.weight.grad
        assert grad is not None
        self.assertGreater(float(grad.abs().sum().item()), 0)
        self.assertEqual(set(tracker.result()), {"loss", "ranking_error", "batches"})
        self.assertIs(tracker.batches[0], result)

        restored = TokenModel().double()
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored.projection.weight, model.projection.weight)

    def test_validation_logs_the_returned_snapshot_once(self) -> None:
        writer = Mock()
        metric = ComputeCounter()
        trainer = build_trainer(
            TokenModel(),
            writer,
            evaluation_metrics=MetricTracker(
                "loss", "ranking_error", metrics=(metric,)
            ),
        )
        result = trainer.validate(1)
        self.assertEqual(metric.reads, 1)
        self.assertEqual(result["val_counter"], 1.0)
        writer.add_scalar.assert_any_call("counter", result["val_counter"])

    def test_alternate_trackers_run_real_passes(self) -> None:
        train, validation, inference = (RecordingTracker() for _ in range(3))
        trainer = build_trainer(
            TokenModel(), Mock(), train_metrics=train, evaluation_metrics=validation
        )
        self.assertEqual(trainer.train_epoch(1)["batches"], 1.0)
        results = trainer.validate(1)
        self.assertEqual(
            (results["val_batches"], results["val_second_batches"]), (1.0, 1.0)
        )
        self.assertEqual(train.resets, 1)
        self.assertEqual(validation.resets, 2)
        self.assertEqual(validation.completed_partitions, [1, 1])
        loader = DataLoader(TokenDataset(), batch_size=1)
        runner = Inferencer(
            model=trainer.model,
            config=OmegaConf.create({"inferencer": {"device_tensors": ["tokens"]}}),
            device="cpu",
            dataloaders={"first": loader, "second": loader},
            save_path=None,
            skip_model_load=True,
            evaluation_metrics=inference,
        )
        self.assertEqual(
            runner.run_inference(),
            {"first": {"batches": 2.0}, "second": {"batches": 2.0}},
        )
        self.assertEqual(inference.resets, 2)
        self.assertEqual(inference.completed_partitions, [2, 2])

    def test_unlabelled_losses_use_explicit_or_unit_weights(self) -> None:
        class WeightedRankingLoss(RankingLoss):
            def forward(
                self, scores: Tensor, relevance: Tensor, **batch: object
            ) -> dict[str, Tensor]:
                return {
                    **super().forward(scores, relevance, **batch),
                    "observations": torch.tensor(len(scores)),
                }

        trainer = build_trainer(TokenModel(), Mock())
        nn.init.zeros_(trainer.model.projection.weight)
        trainer.criterion = WeightedRankingLoss()
        trainer.is_train = False
        for field, expected in (("observations", 5 / 3), (None, 2)):
            trainer.cfg_trainer.loss_weight_key = field
            tracker = MetricTracker("loss", "ranking_error")
            for values in (torch.ones(2, 1), torch.tensor([[3.0**0.5]])):
                trainer.process_batch(
                    {"tokens": torch.zeros(len(values), 2), "relevance": values},
                    tracker,
                )
            for value in tracker.result().values():
                self.assertAlmostEqual(value, expected, places=6)

    def test_baseline_loads_pre_migration_parameter_keys(self) -> None:
        old_network = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )
        old_state = {
            f"net.{name}": value for name, value in old_network.state_dict().items()
        }
        model = BaselineModel(n_feats=1024, n_class=10)
        model.load_state_dict(old_state, strict=True)
        self.assertEqual(tuple(model.state_dict()), tuple(old_state))
        self.assertIsInstance(model, BaseModel)
        self.assertIsInstance(ExampleLoss(), BaseLoss)
