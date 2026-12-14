from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from itertools import repeat

from torch import device as TorchDevice
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.utils.collate import Batch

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
