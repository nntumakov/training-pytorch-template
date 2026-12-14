from collections.abc import Sequence
from contextlib import nullcontext
from logging import Logger

from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import device as TorchDevice
from torch.utils.data import DataLoader

from src.datasets.utils.collate import Batch, collate_fn
from src.datasets.utils.partitions import (
    BatchTransforms,
    move_batch_transforms_to_device,
    select_splits,
)
from src.datasets.utils.partitions import (
    inf_loop as inf_loop,
)
from src.logger.events import run_stage
from src.utils.init import set_worker_seed


def get_dataloaders(
    config: DictConfig,
    device: str | TorchDevice,
    *,
    splits: Sequence[str] | None = None,
    training: bool = True,
    logger: Logger | None = None,
) -> tuple[dict[str, DataLoader[Batch]], BatchTransforms | None]:
    """
    Create dataloaders for each of the dataset partitions.
    Also creates instance and batch transforms.

    Args:
        config (DictConfig): hydra experiment config.
        device (str): device to use for batch transforms.
    Returns:
        dataloaders (dict[DataLoader]): dict containing dataloader for a
            partition defined by key.
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
    """
    selected = select_splits(config.datasets.keys(), splits)

    batch_transforms: BatchTransforms | None = instantiate(
        config.transforms.batch_transforms
    )
    move_batch_transforms_to_device(batch_transforms, device)

    dataloaders: dict[str, DataLoader[Batch]] = {}
    for dataset_partition in selected:
        stage = (
            run_stage(logger, "data", split=dataset_partition)
            if logger is not None
            else nullcontext()
        )
        with stage as outcome:
            dataset = instantiate(config.datasets[dataset_partition])

            is_train = training and dataset_partition == "train"
            if is_train and config.dataloader.batch_size > len(dataset):
                raise ValueError(
                    f"The training batch size ({config.dataloader.batch_size}) "
                    f"exceeds the dataset length ({len(dataset)}) with drop_last enabled"
                )

            partition_dataloader: DataLoader[Batch] = instantiate(
                config.dataloader,
                dataset=dataset,
                collate_fn=config.dataloader.get("collate_fn", collate_fn),
                drop_last=is_train,
                shuffle=is_train,
                worker_init_fn=set_worker_seed,
            )
            dataloaders[dataset_partition] = partition_dataloader
            if outcome is not None:
                outcome.update(samples=len(dataset), batches=len(partition_dataloader))

    return dataloaders, batch_transforms
