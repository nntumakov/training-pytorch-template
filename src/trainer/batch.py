from collections.abc import Sequence

from torch import device as TorchDevice

from src.datasets.utils.collate import Batch
from src.datasets.utils.partitions import BatchTransforms


def prepare_batch(
    batch: Batch,
    *,
    device: str | TorchDevice,
    device_tensors: Sequence[str],
    transforms: BatchTransforms | None,
    phase: str,
) -> Batch:
    """Move selected fields to the target device and apply transforms for one phase."""
    for name in device_tensors:
        batch[name] = batch[name].to(device)
    phase_transforms = transforms.get(phase) if transforms is not None else None
    if phase_transforms is not None:
        for name, transform in phase_transforms.items():
            batch[name] = transform(batch[name])
    return batch
