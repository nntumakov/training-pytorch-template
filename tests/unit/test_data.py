import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import torch

from src.datasets import DatasetItem
from src.datasets.example import ExampleDataset
from src.datasets.utils.collate import collate_fn


class DataTest(unittest.TestCase):
    def test_concurrent_cold_loads_publish_the_split_once(self) -> None:
        started, release, competing = Event(), Event(), Event()
        original = ExampleDataset._create_index

        def generate(
            dataset: ExampleDataset,
            input_length: int,
            classes: int,
            length: int,
            name: str,
        ):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test did not release cache generation")
            return original(dataset, input_length, classes, length, name)

        def load_second() -> ExampleDataset:
            competing.set()
            return ExampleDataset(4, 2, 3, name="shared")

        with (
            TemporaryDirectory() as directory,
            patch("src.datasets.example.ROOT_PATH", Path(directory)),
            patch.object(
                ExampleDataset, "_create_index", autospec=True, side_effect=generate
            ) as generation,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(ExampleDataset, 4, 2, 3, "shared")
            try:
                self.assertTrue(started.wait(5))
                second = pool.submit(load_second)
                self.assertTrue(competing.wait(5))
                self.assertFalse(
                    (Path(directory) / "data/example/shared/index.json").exists()
                )
            finally:
                release.set()
            first_data, second_data = first.result(timeout=5), second.result(timeout=5)
            generation.assert_called_once()
            self.assertEqual(len(first_data), 3)
            for index in range(len(first_data)):
                self.assertEqual(
                    first_data[index]["labels"], second_data[index]["labels"]
                )
                torch.testing.assert_close(
                    first_data[index]["data_object"], second_data[index]["data_object"]
                )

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
