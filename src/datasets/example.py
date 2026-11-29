from hashlib import sha256
from typing import Any, cast

import torch
from tqdm.auto import tqdm

from src.datasets.abstract import BaseDataset, DatasetRecord
from src.utils.io import ROOT_PATH, directory_lock, read_json, write_json


class ExampleDataset(BaseDataset):
    """
    Example of a nested dataset class to show basic structure.

    Uses random vectors as objects and random integers between
    0 and n_classes-1 as labels.
    """

    def __init__(
        self,
        input_length: int,
        n_classes: int,
        dataset_length: int,
        name: str = "train",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            input_length (int): length of the random vector.
            n_classes (int): number of classes.
            dataset_length (int): the total number of elements in
                this random dataset.
            name (str): partition name
        """
        index_path = ROOT_PATH / "data" / "example" / name / "index.json"

        if not index_path.is_file():
            with directory_lock(index_path.parent):
                if not index_path.is_file():
                    self._create_index(input_length, n_classes, dataset_length, name)
        index = cast(list[DatasetRecord], read_json(index_path))

        super().__init__(index, *args, **kwargs)

    def _create_index(
        self, input_length: int, n_classes: int, dataset_length: int, name: str
    ) -> list[DatasetRecord]:
        """
        Generate an index with a split-specific RNG that leaves the run RNG intact.

        Args:
            input_length (int): length of the random vector.
            n_classes (int): number of classes.
            dataset_length (int): the total number of elements in
                this random dataset.
            name (str): partition name
        Returns:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        """
        index: list[DatasetRecord] = []
        data_path = ROOT_PATH / "data" / "example" / name
        data_path.mkdir(exist_ok=True, parents=True)

        split_seed = int.from_bytes(sha256(name.encode()).digest()[:8], "big")
        generator = torch.Generator().manual_seed(
            (torch.initial_seed() + split_seed) % 2**64
        )
        number_of_zeros = len(str(dataset_length))

        for i in tqdm(range(dataset_length), disable=None):
            example_path = data_path / f"{i:0{number_of_zeros}d}.pt"
            example_data = torch.randn(input_length, generator=generator)
            example_label = int(
                torch.randint(n_classes, size=(1,), generator=generator).item()
            )
            torch.save(example_data, example_path)

            index.append({"path": str(example_path), "label": example_label})

        write_json(index, data_path / "index.json", atomic=True)

        return index
