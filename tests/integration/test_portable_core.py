"""Exercise a task with padded input and source-only inference in a fresh process."""

import json
import logging
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.datasets.utils.collate import Batch
from src.logger import LocalLogger
from src.metrics import PartitionMetric
from src.metrics.tracker import BaseMetricTracker
from src.trainer import BaseInferencer, Trainer, fit
from src.utils.io import directory_lock


class Sequences(Dataset[Batch]):
    def __init__(self, *rows: list[float]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Batch:
        return {"src": torch.tensor(self.rows[index])}


def pad(rows: list[Batch]) -> Batch:
    data = pad_sequence([row["src"] for row in rows], batch_first=True)
    return {"src": data, "valid": data.ne(0).sum()}


class Scale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.factor = nn.Parameter(torch.tensor(1.0))

    def forward(self, src: Tensor, **batch: Tensor) -> Batch:
        return {"scores": src * self.factor}


class MaskedLoss(nn.Module):
    def forward(self, src: Tensor, scores: Tensor, valid: Tensor) -> Batch:
        return {"loss": (scores - 2 * src).square().sum() / valid}


class SequenceTrainer(Trainer):
    def forward_batch(self, batch: Batch) -> None:
        super().forward_batch(batch)
        if not self.is_train:
            batch["predictions"] = batch["scores"].detach()


class Total(PartitionMetric):
    def reset(self) -> None:
        self.total = 0.0

    def update(self, **batch: Tensor) -> None:
        self.total += self(**batch)

    def __call__(self, **batch: Tensor) -> float:
        return float(batch["predictions"].sum())

    def compute(self) -> float:
        return self.total


class Predict(BaseInferencer):
    def process_batch(
        self,
        batch_idx: int,
        batch: Batch,
        metrics: BaseMetricTracker | None,
        part: str,
        *,
        sample_offset: int | None = None,
    ) -> Batch:
        assert metrics is not None and set(batch) == {"src"}
        prepared = self.prepare_batch(batch)
        metrics.update_batch({"predictions": self.model(**prepared)["scores"]})
        return prepared


def assemble(directory: Path, epochs: int, resume: str | None = None) -> Trainer:
    model = Scale()
    rows = Sequences([1.0], [2.0, 3.0], [4.0])
    loader = DataLoader(rows, batch_size=2, collate_fn=pad)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return SequenceTrainer(
        model=model,
        criterion=MaskedLoss(),
        metrics={"train": [], "inference": [Total()]},
        optimizer=optimizer,
        lr_scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5),
        config={
            "trainer": {
                "n_epochs": epochs,
                "save_period": 1,
                "monitor": "min val_Total",
                "loss_weight_key": "valid",
                "device_tensors": ["src", "valid"],
                "resume_from": resume,
            },
            "writer": {"loss_names": ["loss"]},
        },
        device="cpu",
        dataloaders={"train": loader, "val": loader},
        logger=logging.getLogger(__name__),
        writer=LocalLogger(directory=directory),
    )


def exercise(directory: Path) -> None:
    trainer = assemble(directory, 1)
    first = fit(trainer, directory)
    factor = trainer.model.state_dict()["factor"].item()
    assert 1 < factor < 2
    val = first.history[0]["validation"]
    assert abs(val["val_Total"] - 10 * factor) < 1e-5
    assert abs(val["val_loss"] - 30 * (2 - factor) ** 2 / 4) < 1e-5
    trainer.writer.close()

    resumed = assemble(directory, 2, "checkpoint-epoch1.pth")
    result = fit(resumed, directory)
    assert result.history[:1] == first.history
    assert result.history[1]["learning_rates"] == [0.0025]
    assert result.history[1]["validation"]["val_Total"] > val["val_Total"]
    assert result.selection_score == val["val_Total"]
    assert resumed.model.state_dict()["factor"].item() == factor
    assert json.loads((directory / "plots/history.json").read_text()) == result.history
    resumed.writer.close()

    evaluator = Predict(
        model=Scale(),
        config={
            "inferencer": {
                "device_tensors": ["src"],
                "from_pretrained": result.checkpoint,
            }
        },
        device="cpu",
        dataloaders={"test": DataLoader(Sequences([3.0]))},
        metrics={"inference": [Total()]},
        save_path=None,
    )
    assert abs(evaluator.run_inference()["test"]["Total"] - 3 * factor) < 1e-5
    forbidden = {
        "hydra",
        "omegaconf",
        "torchvision",
        "torchmetrics",
        "matplotlib",
        "wandb",
        "comet_ml",
        "mlflow",
        "optuna",
    }
    assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)


class PortableCoreTest(unittest.TestCase):
    def test_portable_run_protects_artifacts(self) -> None:
        with TemporaryDirectory() as root:
            directory = Path(root).resolve() / "run"
            trainer = assemble(directory, 1)
            with (
                directory_lock(directory),
                self.assertRaisesRegex(ValueError, "already in use"),
            ):
                fit(trainer, directory)
            directory.mkdir()
            best = directory / "model_best.pth"
            best.write_bytes(b"prior")
            with self.assertRaises(FileExistsError):
                fit(trainer, directory)
            self.assertEqual(best.read_bytes(), b"prior")
            trainer.writer.close()

    def test_train_resume_and_predict(self) -> None:
        process = subprocess.run(
            [sys.executable, "-m", "tests.integration.test_portable_core"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        exercise(Path(root))
