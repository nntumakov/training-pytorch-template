import torch

from src.datasets.utils.collate import Batch
from src.metrics.tracker import BaseMetricTracker
from src.trainer.abstract import BaseTrainer, RecoverableBatchOOM


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def forward_batch(self, batch: Batch) -> None:
        """Add model outputs and losses to the prepared batch."""
        batch.update(self.model(**batch))
        batch.update(self.criterion(**batch))

    def process_batch(self, batch: Batch, metrics: BaseMetricTracker) -> Batch:
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (BaseMetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        try:
            batch = self.prepare_batch(batch)

            if self.is_train:
                self.optimizer.zero_grad()

            self.forward_batch(batch)
            weight_key = self.cfg_trainer.get("loss_weight_key")
            labels = batch.get("labels")
            loss_weight = labels.shape[0] if labels is not None and labels.ndim else 1
            if weight_key is not None:
                weight = batch.get(weight_key)
                if weight is None or weight.numel() != 1:
                    raise ValueError(
                        f"Loss weight field {weight_key!r} must be a scalar"
                    )
                count = weight.item()
                if type(count) is not int or count < 1:
                    raise ValueError(
                        f"Loss weight field {weight_key!r} must be a positive integer"
                    )
                loss_weight = count

            if self.is_train:
                batch["loss"].backward()
                self._clip_grad_norm()
        except torch.cuda.OutOfMemoryError as error:
            if not self.is_train or not self.skip_oom:
                raise
            raise RecoverableBatchOOM(str(error)) from error

        if self.is_train:
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        for loss_name in self.config["writer"]["loss_names"]:
            metrics.update(loss_name, batch[loss_name], n=loss_weight)

        metrics.update_batch(batch)
        return batch

    def _process_training_batch(
        self, batch: Batch, metrics: BaseMetricTracker
    ) -> Batch:
        return self.process_batch(batch, metrics)
