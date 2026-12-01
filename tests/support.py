from collections.abc import Sequence
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.data import Dataset

from src.logger import BaseWriter
from src.metrics import BaseMetric, PartitionMetric
from src.trainer import Inferencer, Trainer
from src.utils.io import ROOT_PATH


class IndexedExamples(Dataset[dict[str, Tensor]]):
    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {"data_object": torch.tensor([1.0, 0.0]), "labels": torch.tensor(index)}

    def __len__(self) -> int:
        return 15


class RecordingWriter(BaseWriter):
    """Write to memory and assert that checkpoint callbacks see published files."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.closed = 0
        self.steps: list[tuple[int, str]] = []
        self.scalars: list[tuple[str, float]] = []
        self.checkpoints: list[tuple[str, str]] = []
        self.close_error: Exception | None = None

    def set_step(self, step: int, mode: str = "train") -> None:
        self.steps.append((step, mode))

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        self.scalars.append((scalar_name, scalar))

    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(checkpoint_path)
        self.checkpoints.append((checkpoint_path, save_dir))

    def close(self) -> None:
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


class PlainClassifier(nn.Module):
    def __init__(self, n_feats: int, n_class: int, fc_hidden: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_feats, n_class)

    def forward(self, data_object: Tensor, **batch: object) -> dict[str, Tensor]:
        return {"logits": self.linear(data_object)}


class PlainLoss(nn.Module):
    def forward(
        self, logits: Tensor, labels: Tensor, **batch: object
    ) -> dict[str, Tensor]:
        return {"loss": nn.functional.cross_entropy(logits, labels)}


class StatefulLoss(PlainLoss):
    def __init__(self, initial: int = 0) -> None:
        super().__init__()
        self.register_buffer("training_batches", torch.tensor(initial))

    def forward(
        self, logits: Tensor, labels: Tensor, **batch: object
    ) -> dict[str, Tensor]:
        if self.training:
            self.training_batches.add_(1)
        return super().forward(logits, labels, **batch)


class WeightedExamples(Dataset[dict[str, Tensor]]):
    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "data_object": torch.zeros(1024),
            "labels": torch.tensor(1 if index < 2 else 3),
        }


class WeightedLoss(PlainLoss):
    def forward(
        self, logits: Tensor, labels: Tensor, **batch: object
    ) -> dict[str, Tensor]:
        value = logits.sum() * 0 + labels.float().mean()
        return {
            "loss": value,
            "auxiliary": value,
            "observations": labels.new_tensor(labels.numel()),
        }


class ObservationCount(PartitionMetric):
    def __init__(self) -> None:
        super().__init__("observations")
        self.reset()

    def __call__(self, **batch: Tensor) -> float:
        return float(batch["labels"].numel())

    def update(self, **batch: Tensor) -> None:
        self.count += int(self(**batch))

    def compute(self) -> float:
        return float(self.count)

    def reset(self) -> None:
        self.count = 0


class CriterionValue(BaseMetric):
    def __call__(self, loss: Tensor, **batch: Tensor) -> Tensor:
        return loss


class ConfiguredTrainer(Trainer):
    def validate(self, epoch: int) -> dict[str, float]:
        return {**super().validate(epoch), "val_custom": 1.0}


class ConfiguredInferencer(Inferencer):
    def run_inference(
        self, splits: Sequence[str] | None = None
    ) -> dict[str, dict[str, float]]:
        metrics = super().run_inference(splits)
        return {name: {**scores, "custom": 2.0} for name, scores in metrics.items()}


def recipe(**overrides: str) -> DictConfig:
    """Compose a CPU training recipe that constructs a custom writer through Hydra."""
    with initialize_config_dir(
        config_dir=str(ROOT_PATH / "configs"), version_base=None
    ):
        return compose(
            "baseline",
            overrides=[
                "datasets=example_onebatchtest",
                "trainer.device=cpu",
                "trainer.n_epochs=1",
                "trainer.epoch_len=1",
                "dataloader.num_workers=0",
                "writer._target_=tests.support.RecordingWriter",
                *(f"{key}={value}" for key, value in overrides.items()),
            ],
        )
