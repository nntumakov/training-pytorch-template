from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import nullcontext
from itertools import repeat
from logging import Logger

from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import device as TorchDevice
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.utils.collate import Batch, collate_fn
from src.logger.events import run_stage
from src.utils.init import set_worker_seed

BatchTransforms = Mapping[str, MutableMapping[str, nn.Module] | None]


def inf_loop(dataloader: DataLoader[Batch]) -> Iterator[Batch]:
    """
    Wrapper function for endless dataloader.
    Used for iteration-based training scheme.

    Args:
        dataloader (DataLoader): classic finite dataloader.
    """
    for loader in repeat(dataloader):
        yield from loader


def move_batch_transforms_to_device(
    batch_transforms: BatchTransforms | None, device: str | TorchDevice
) -> None:
    """
    Move batch_transforms to device.

    Notice that batch transforms are applied on the batch
    that may be on GPU. Therefore, it is required to put
    batch transforms on the device. We do it here.

    Batch transforms are required to be an instance of nn.Module.
    If several transforms are applied sequentially, use nn.Sequential
    in the config (not torchvision.Compose).

    Args:
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
        device (str): device to use for batch transforms.
    """
    if batch_transforms is None:
        return

    for transforms in batch_transforms.values():
        if transforms is not None:
            for transform_name in transforms.keys():
                transforms[transform_name] = transforms[transform_name].to(device)


def select_splits(
    available: Iterable[str], splits: Sequence[str] | None
) -> tuple[str, ...]:
    names = tuple(available)
    if splits is None:
        return names

    selected: set[str] = set()
    for split in splits:
        if split not in names:
            raise ValueError(f"Unknown split {split!r}; available splits: {names}")
        if split in selected:
            raise ValueError(f"Duplicate split {split!r}")
        selected.add(split)
    return tuple(splits)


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
                collate_fn=collate_fn,
                drop_last=is_train,
                shuffle=is_train,
                worker_init_fn=set_worker_seed,
            )
            dataloaders[dataset_partition] = partition_dataloader
            if outcome is not None:
                outcome.update(samples=len(dataset), batches=len(partition_dataloader))

    return dataloaders, batch_transforms
