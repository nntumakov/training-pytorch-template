import unittest
from unittest.mock import patch

import torch

from src.datasets.utils.core import BatchTransforms
from src.trainer.batch import prepare_batch
from src.transforms import Normalize1D


class BatchTransformTest(unittest.TestCase):
    def test_prepare_batch_moves_selected_fields_and_selects_phase(self) -> None:
        transforms: BatchTransforms = {
            "train": {"values": Normalize1D(mean=1.0, std=2.0)},
            "inference": {"values": Normalize1D(mean=3.0, std=1.0)},
        }
        tensor_to = torch.Tensor.to
        moves: list[tuple[torch.Tensor, str]] = []

        def move(tensor: torch.Tensor, device: str) -> torch.Tensor:
            moves.append((tensor, device))
            return tensor_to(tensor, device)

        for phase, expected in (
            ("train", torch.tensor([1.0, 2.0])),
            ("inference", torch.tensor([0.0, 2.0])),
        ):
            with (
                self.subTest(phase=phase),
                patch.object(torch.Tensor, "to", new=move),
            ):
                moves.clear()
                values = torch.tensor([3.0, 5.0])
                metadata = torch.tensor(3)
                batch = {"values": values, "metadata": metadata}
                result = prepare_batch(
                    batch,
                    device="cpu",
                    device_tensors=("values",),
                    transforms=transforms,
                    phase=phase,
                )
                self.assertIs(result, batch)
                self.assertIs(result["metadata"], metadata)
                self.assertEqual(len(moves), 1)
                self.assertIs(moves[0][0], values)
                self.assertEqual(moves[0][1], "cpu")
                torch.testing.assert_close(result["values"], expected)
