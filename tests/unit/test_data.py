import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from src.datasets import DatasetItem
from src.datasets.example import ExampleDataset
from src.datasets.utils.collate import collate_fn


class DataTest(unittest.TestCase):
    def test_example_dataset_keeps_rng_state_on_cache_miss_and_hit(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch("src.datasets.example.ROOT_PATH", Path(directory)),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(42)
            initial_state = torch.random.get_rng_state()
            train = ExampleDataset(4, 2, 2, name="train")
            validation = ExampleDataset(4, 2, 2, name="val")
            cached_train = ExampleDataset(4, 2, 2, name="train")

            self.assertTrue(torch.equal(torch.random.get_rng_state(), initial_state))
            torch.testing.assert_close(
                train[0]["data_object"], cached_train[0]["data_object"]
            )
            self.assertFalse(
                torch.equal(train[0]["data_object"], validation[0]["data_object"])
            )

    def test_collate_keeps_order_shape_and_label_dtype(self) -> None:
        items: list[DatasetItem] = [
            {"data_object": torch.tensor([1.0, 2.0]), "labels": 3},
            {"data_object": torch.tensor([4.0, 5.0]), "labels": 1},
        ]
        batch = collate_fn(items)
        torch.testing.assert_close(
            batch["data_object"], torch.tensor([[1.0, 2.0], [4.0, 5.0]])
        )
        torch.testing.assert_close(
            batch["labels"], torch.tensor([3, 1], dtype=torch.long)
        )
