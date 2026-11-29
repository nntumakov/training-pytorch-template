from collections.abc import Iterable, Mapping
from itertools import islice
from logging import Logger
from typing import Any

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.utils.collate import Batch
from src.datasets.utils.core import BatchTransforms, inf_loop
from src.logger import BaseWriter
from src.metrics import Metrics
from src.metrics.tracker import BaseMetricTracker, MetricTracker
from src.trainer.batch import prepare_batch


class BaseTrainer:
    """
    Base class for all trainers.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        metrics: Metrics,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler | None,
        config: DictConfig,
        device: str | torch.device,
        dataloaders: Mapping[str, DataLoader[Batch]],
        logger: Logger,
        writer: BaseWriter,
        epoch_len: int | None = None,
        skip_oom: bool = False,
        batch_transforms: BatchTransforms | None = None,
        *,
        train_metrics: BaseMetricTracker | None = None,
        evaluation_metrics: BaseMetricTracker | None = None,
    ) -> None:
        """
        Args:
            model (nn.Module): PyTorch model.
            criterion (nn.Module): loss function for model training.
            metrics (dict): dict with the definition of metrics for training
                (metrics[train]) and inference (metrics[inference]). Each
                metric is an instance of src.metrics.BaseMetric.
            optimizer (Optimizer): optimizer for the model.
            lr_scheduler (LRScheduler): learning rate scheduler for the
                optimizer.
            config (DictConfig): experiment config containing training config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            logger (Logger): logger that logs output.
            writer (BaseWriter): experiment tracker.
            epoch_len (int | None): number of steps in each epoch for
                iteration-based training. If None, use epoch-based
                training (len(dataloader)).
            skip_oom (bool): skip batches with the OutOfMemory error.
            batch_transforms (dict[Callable] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            train_metrics: tracker for training, constructed from the recipe by default.
            evaluation_metrics: tracker reset before each validation partition.
        """
        self.is_train = True

        self.config = config
        self.cfg_trainer = self.config.trainer

        self.device = device
        self.skip_oom = skip_oom

        self.logger = logger
        self.log_step = config.trainer.get("log_step", 50)

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.batch_transforms = batch_transforms

        train_dataloader = dataloaders["train"]
        self.train_dataloader: Iterable[Batch]
        if epoch_len is None:
            self.train_dataloader = train_dataloader
            self.epoch_len = len(train_dataloader)
        else:
            self.train_dataloader = inf_loop(train_dataloader)
            self.epoch_len = epoch_len

        self.evaluation_dataloaders = {
            k: v for k, v in dataloaders.items() if k != "train"
        }

        self.writer = writer

        self.metrics = metrics
        if train_metrics is None:
            train_metrics = MetricTracker(
                *self.config.writer.loss_names, "grad_norm", metrics=metrics["train"]
            )
        if evaluation_metrics is None:
            evaluation_metrics = MetricTracker(
                *self.config.writer.loss_names, metrics=metrics["inference"]
            )
        self.train_metrics = train_metrics
        self.evaluation_metrics = evaluation_metrics

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """
        Run the training batches for one epoch and report their metrics.

        Args:
            epoch (int): current training epoch.
        Returns:
            logs (dict): logs that contain the average loss and metric in
                this epoch.
        """
        self.is_train = True
        self.model.train()
        self.criterion.train()
        self.train_metrics.reset()
        self.writer.set_step((epoch - 1) * self.epoch_len)
        self.writer.add_scalar("epoch", epoch)
        for batch_idx, batch in enumerate(
            tqdm(
                islice(self.train_dataloader, self.epoch_len),
                desc="train",
                total=self.epoch_len,
            )
        ):
            try:
                batch = self._process_training_batch(
                    batch,
                    metrics=self.train_metrics,
                )
            except torch.cuda.OutOfMemoryError as e:
                if self.skip_oom:
                    self.logger.warning("OOM on batch. Skipping batch.")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            self.train_metrics.update("grad_norm", self._get_grad_norm())

            if batch_idx % self.log_step == 0:
                self.writer.set_step((epoch - 1) * self.epoch_len + batch_idx)
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f}".format(
                        epoch, self._progress(batch_idx), batch["loss"].item()
                    )
                )
                self.writer.add_scalar(
                    "learning rate", self.optimizer.param_groups[0]["lr"]
                )
                for name, value in self.train_metrics.result().items():
                    self.writer.add_scalar(name, value)
                self._log_batch(batch_idx, batch)

        return self.train_metrics.result()

    def validate(self, epoch: int) -> dict[str, float]:
        return {
            f"{part}_{name}": value
            for part, loader in self.evaluation_dataloaders.items()
            for name, value in self._evaluation_epoch(epoch, part, loader).items()
        }

    def _evaluation_epoch(
        self, epoch: int, part: str, dataloader: DataLoader[Batch]
    ) -> dict[str, float]:
        """
        Evaluate model on the partition after training for an epoch.

        Args:
            epoch (int): current training epoch.
            part (str): partition to evaluate on
            dataloader (DataLoader): dataloader for the partition.
        Returns:
            logs (dict): logs that contain the information about evaluation.
        """
        self.is_train = False
        self.model.eval()
        self.criterion.eval()
        self.evaluation_metrics.reset()
        last_batch: tuple[int, Batch] | None = None
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self._process_training_batch(
                    batch,
                    metrics=self.evaluation_metrics,
                )
                last_batch = batch_idx, batch
            if last_batch is None:
                raise ValueError(f"Validation split {part!r} contains no batches")
            self.writer.set_step(epoch * self.epoch_len, part)
            snapshot = self.evaluation_metrics.result()
            for name, value in snapshot.items():
                self.writer.add_scalar(name, value)
            self._log_batch(*last_batch, part)

        return snapshot

    def prepare_batch(self, batch: Batch) -> Batch:
        return prepare_batch(
            batch,
            device=self.device,
            device_tensors=self.cfg_trainer.device_tensors,
            transforms=self.batch_transforms,
            phase="train" if self.is_train else "inference",
        )

    def _clip_grad_norm(self) -> None:
        """
        Clips the gradient norm by the value defined in
        config.trainer.max_grad_norm
        """
        if self.config["trainer"].get("max_grad_norm", None) is not None:
            clip_grad_norm_(
                self.model.parameters(), self.config["trainer"]["max_grad_norm"]
            )

    @torch.no_grad()
    def _get_grad_norm(self, norm_type: float | str | None = 2) -> float:
        """
        Calculates the gradient norm for logging.

        Args:
            norm_type (float | str | None): the order of the norm.
        Returns:
            total_norm (float): the calculated norm.
        """
        norms = [
            torch.norm(grad.detach(), norm_type)
            for param in self.model.parameters()
            if (grad := param.grad) is not None
        ]
        if not norms:
            return 0.0
        return float(torch.norm(torch.stack(norms), norm_type).item())

    def _progress(self, batch_idx: int) -> str:
        """
        Calculates the percentage of processed batch within the epoch.

        Args:
            batch_idx (int): the current batch index.
        Returns:
            progress (str): contains current step and percentage
                within the epoch.
        """
        base = "[{}/{} ({:.0f}%)]"
        current = batch_idx
        total = self.epoch_len
        n_samples = getattr(self.train_dataloader, "n_samples", None)
        batch_size = getattr(self.train_dataloader, "batch_size", None)
        if isinstance(n_samples, int) and isinstance(batch_size, int):
            current = batch_idx * batch_size
            total = n_samples
        return base.format(current, total, 100.0 * current / total)

    def _process_training_batch(
        self, batch: Batch, metrics: BaseMetricTracker
    ) -> Batch:
        """Process a batch during training or validation."""
        raise NotImplementedError

    def _log_batch(self, batch_idx: int, batch: Batch, mode: str = "train") -> None:
        """Optionally report a processed batch through the writer.

        Training passes the current logging batch with mode "train".
        Validation passes the last batch and the actual split name.
        """

    def state_dict(self) -> dict[str, Any]:
        return {
            "arch": type(self.model).__name__,
            "state_dict": self.model.state_dict(),
            "criterion_state_dict": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": (
                self.lr_scheduler.state_dict()
                if self.lr_scheduler is not None
                else None
            ),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        restore_optimizer: bool,
        restore_criterion: bool = True,
    ) -> None:
        self.model.load_state_dict(state["state_dict"])
        if restore_criterion and "criterion_state_dict" in state:
            self.criterion.load_state_dict(state["criterion_state_dict"])
        if restore_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
            if self.lr_scheduler is not None and state["lr_scheduler"] is not None:
                self.lr_scheduler.load_state_dict(state["lr_scheduler"])
