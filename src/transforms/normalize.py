from torch import Tensor, nn


class Normalize1D(nn.Module):
    """
    Batch-version of Normalize for 1D Input.
    Used as an example of a batch transform.
    """

    def __init__(self, mean: float, std: float) -> None:
        """
        Args:
            mean (float): mean used in the normalization.
            std (float): std used in the normalization.
        """
        super().__init__()

        self.mean = mean
        self.std = std

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x (Tensor): input tensor.
        Returns:
            x (Tensor): normalized tensor.
        """
        x = (x - self.mean) / self.std
        return x
