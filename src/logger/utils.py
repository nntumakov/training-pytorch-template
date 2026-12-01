import io
import logging
import logging.config
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from omegaconf import DictConfig
from PIL import Image
from torch import Tensor
from torchvision.transforms import ToTensor

from src.utils.io import read_json

LOG_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "simple": {"format": "%(message)s"},
        "datetime": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "simple",
            "stream": "ext://sys.stdout",
        },
        "info_file_handler": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "datetime",
            "filename": "info.log",
            "maxBytes": 10485760,
            "backupCount": 20,
            "encoding": "utf8",
        },
    },
    "root": {"level": "INFO", "handlers": ["console", "info_file_handler"]},
}


def setup_logging(
    save_dir: Path,
    log_config: str | Path | None = None,
    default_level: int = logging.INFO,
    append: bool = False,
) -> None:
    """
    Setup logging configuration.

    Args:
        save_dir (Path): path to directory, where all logs and
            checkpoints should be saved.
        log_config (str | Path | None): path to a custom logger config.
            Defaults to the configuration defined in this module.
        default_level (int): default logging level.
        append (bool): if True, append file instead of overwriting.
    """
    if log_config is None:
        config = deepcopy(LOG_CONFIG)
    elif Path(log_config).is_file():
        config = read_json(log_config)
    else:
        logging.getLogger(__name__).warning(
            "Logging configuration file not found: %s", log_config
        )
        logging.basicConfig(level=default_level)
        return

    for handler in config["handlers"].values():
        if "filename" in handler:
            handler["filename"] = str(save_dir / handler["filename"])
            if append:
                handler["mode"] = "a"

    logging.config.dictConfig(config)


def plot_images(imgs: Tensor, config: DictConfig) -> Tensor:
    """
    Combine several images into one figure.

    Args:
        imgs (Tensor): array of images (B X C x H x W).
        config (DictConfig): hydra experiment config.
    Returns:
        image (Tensor): a single figure with imgs plotted side-to-side.
    """
    names = config.writer.names
    figsize = config.writer.figsize
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(names), squeeze=False)
    for i in range(len(names)):
        img = imgs[i].permute(1, 2, 0)
        axes[0, i].imshow(img)
        axes[0, i].set_title(names[i])
        axes[0, i].axis("off")
    with io.BytesIO() as buf:
        fig.tight_layout()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        with Image.open(buf) as image:
            return ToTensor()(image)


def write_wav(path: Path, samples: NDArray, sample_rate: int | None) -> None:
    """Encode a sample-first mono or multichannel signal as PCM WAV."""
    if sample_rate is None or sample_rate <= 0:
        raise ValueError("WAV logging requires a positive sample rate")
    if samples.ndim not in (1, 2):
        raise ValueError("Audio must have shape [samples] or [samples, channels]")
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams(
            (
                1 if pcm.ndim == 1 else pcm.shape[1],
                2,
                sample_rate,
                0,
                "NONE",
                "not compressed",
            )
        )
        output.writeframes(pcm.tobytes())
