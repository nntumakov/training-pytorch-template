from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.utils.collate import Batch
from src.datasets.utils.core import BatchTransforms, select_splits
from src.metrics import Metrics
from src.metrics.tracker import BaseMetricTracker, MetricTracker
from src.trainer.batch import prepare_batch
from src.trainer.checkpoint import load_weights


class Inferencer:
    """Evaluate a fitted model and optionally export predictions."""

    def __init__(
        self,
        model: nn.Module,
        config: DictConfig,
        device: str | torch.device,
        dataloaders: Mapping[str, DataLoader[Batch]],
        save_path: str | Path | None,
        metrics: Metrics | None = None,
        batch_transforms: BatchTransforms | None = None,
        skip_model_load: bool = False,
        *,
        evaluation_metrics: BaseMetricTracker | None = None,
    ) -> None:
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
            evaluation_metrics: tracker reset before each inference partition.
        """
        self.device_tensors: Sequence[str] = config.inferencer.device_tensors

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        self.save_path = Path(save_path) if save_path is not None else None

        if evaluation_metrics is None:
            evaluation_metrics = MetricTracker(
                metrics=metrics["inference"] if metrics is not None else (),
            )
        self.evaluation_metrics = evaluation_metrics

        if not skip_model_load:
            checkpoint = config.inferencer.get("from_pretrained")
            if checkpoint is None:
                raise ValueError("Provide a checkpoint or set skip_model_load=True")
            load_weights(model, checkpoint)

    def run_inference(
        self, splits: Sequence[str] | None = None
    ) -> dict[str, dict[str, float]]:
        selected = select_splits(self.evaluation_dataloaders, splits)
        return {
            part: self._inference_part(part, self.evaluation_dataloaders[part])
            for part in selected
        }

    def process_batch(
        self,
        batch_idx: int,
        batch: Batch,
        metrics: BaseMetricTracker | None,
        part: str,
        *,
        sample_offset: int | None = None,
    ) -> Batch:
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (BaseMetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
            sample_offset (int | None): number of predictions already exported
                in this partition. Required for custom batch samplers.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        batch = prepare_batch(
            batch,
            device=self.device,
            device_tensors=self.device_tensors,
            transforms=self.batch_transforms,
            phase="inference",
        )

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            metrics.update_batch(batch)

        if self.save_path is not None:
            predictions = batch["logits"].argmax(dim=-1).cpu()
            labels = batch["labels"].detach().cpu()
            if sample_offset is None:
                batch_size = self.evaluation_dataloaders[part].batch_size
                if batch_size is None:
                    raise ValueError("Provide sample_offset for a custom batch sampler")
                sample_offset = batch_idx * batch_size
            for output_id, (prediction, label) in enumerate(
                zip(predictions, labels, strict=True), start=sample_offset
            ):
                output = {"pred_label": prediction.clone(), "label": label.clone()}
                torch.save(output, self.save_path / part / f"output_{output_id}.pth")

        return batch

    def _inference_part(
        self, part: str, dataloader: DataLoader[Batch]
    ) -> dict[str, float]:
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.model.eval()

        self.evaluation_metrics.reset()

        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        sample_offset = 0
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                    sample_offset=sample_offset,
                )
                if self.save_path is not None:
                    sample_offset += batch["logits"].shape[0]

        return self.evaluation_metrics.result()
