import io
import logging
import logging.config
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from omegaconf import DictConfig
from PIL import Image
from torch import Tensor
from torchvision.transforms import ToTensor

from src.utils.io import read_json

plt.switch_backend("agg")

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
        print(f"Warning: logging configuration file is not found in {log_config}.")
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
    fig, axes = plt.subplots(1, len(names), figsize=figsize, squeeze=False)
    for i in range(len(names)):
        img = imgs[i].permute(1, 2, 0)
        axes[0, i].imshow(img)
        axes[0, i].set_title(names[i])
        axes[0, i].axis("off")
    buf = io.BytesIO()
    fig.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    image = ToTensor()(Image.open(buf))

    plt.close()

    return image
