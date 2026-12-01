import logging
import os
import random
import secrets
import shutil
import string
import subprocess
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.logger.utils import setup_logging
from src.utils.io import ROOT_PATH


def set_worker_seed(worker_id: int) -> None:
    """
    Set seed for each dataloader worker.

    For more info, see https://pytorch.org/docs/stable/notes/randomness.html

    Args:
        worker_id (int): id of the worker.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_random_seed(seed: int) -> None:
    """
    Seed training or inference and favor reproducibility over cuDNN benchmarking.

    Args:
        seed (int): defines which seed to use.
    """
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def generate_id(length: int = 8) -> str:
    """
    Generate a random base-36 identifier, following W&B's run ID format.

    Args:
        length (int): length of a string.
    Returns:
        run_id (str): base-36 string with an experiment id.
    """
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def log_git_commit_and_patch(save_dir: Path) -> None:
    """
    Log current git commit and patch to save dir.
    Improves reproducibility by allowing to run the same code version:
        git checkout commit_hash_from_commit_path
        git apply patch_path

    If you created new files and want to have them in patch,
    stage them via git add before running the script.

    Patch can be applied via the following command:
        git apply patch_path

    Args:
        save_dir (Path): directory to save patch and commit in
    """
    commit_path = save_dir / "git_commit.txt"
    patch_path = save_dir / "git_diff.patch"
    with commit_path.open("w") as f:
        subprocess.call(["git", "rev-parse", "HEAD"], cwd=ROOT_PATH, stdout=f)
    with patch_path.open("w") as f:
        subprocess.call(["git", "diff", "HEAD"], cwd=ROOT_PATH, stdout=f)


def resume_config(save_dir: Path) -> str:
    """
    Get run_id from resume config to continue logging
    to the same experiment.

    Args:
        save_dir (Path): path to the directory with the run config.
    Returns:
        run_id (str): base-36 string with experiment id.
    """
    saved_config = OmegaConf.load(save_dir / "config.yaml")
    run_id = saved_config.writer.run_id
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"Invalid training run ID in {save_dir / 'config.yaml'}")
    return run_id


def training_output(root: Path, name: str) -> Path:
    """Resolve a relative training run name within its configured root."""
    relative = Path(name)
    root = root.resolve()
    destination = (root / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or destination == root
        or not destination.is_relative_to(root)
    ):
        raise ValueError(f"writer.run_name must name a directory within {root}")
    return destination


def resume_checkpoint(save_dir: Path, name: str | Path) -> Path:
    """Resolve a completed checkpoint owned by the current run directory."""
    checkpoint = (save_dir / name).resolve()
    if not checkpoint.is_relative_to(save_dir.resolve()):
        raise ValueError(
            "trainer.resume_from must point inside the training run directory"
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def saving_init(save_dir: Path, config: DictConfig) -> None:
    """
    Initialize saving by getting run_id.

    Args:
        save_dir (Path): path to the directory to log everything:
            logs, checkpoints, config, etc.
        config (DictConfig): hydra config for the current experiment.
    """
    save_dir = save_dir.resolve()
    if ROOT_PATH.resolve().is_relative_to(save_dir):
        raise ValueError(f"Training directory cannot contain the project: {save_dir}")
    if (resume_from := config.trainer.get("resume_from")) is not None:
        resume_checkpoint(save_dir, resume_from)
        run_id = resume_config(save_dir)
        snapshot_dir = Path(mkdtemp(prefix="resume-", dir=save_dir))
    else:
        if config.trainer.get("override", False) and save_dir.exists():
            if not all(
                (save_dir / file).is_file() and not (save_dir / file).is_symlink()
                for file in ("config.yaml", "git_commit.txt", "git_diff.patch")
            ):
                raise ValueError(
                    f"Cannot replace an unrecognized training directory: {save_dir}"
                )
            resume_config(save_dir)
            shutil.rmtree(save_dir)
        try:
            save_dir.mkdir(parents=True)
        except FileExistsError as error:
            raise ValueError(
                "Save directory exists. Change the name or set override=True"
            ) from error
        run_id = generate_id(length=config.writer.id_length)
        snapshot_dir = save_dir

    OmegaConf.set_struct(config, False)
    config.writer.run_id = run_id
    OmegaConf.set_struct(config, True)

    OmegaConf.save(config, snapshot_dir / "config.yaml")

    log_git_commit_and_patch(snapshot_dir)


def setup_saving_and_logging(config: DictConfig) -> logging.Logger:
    """
    Initialize the logger, writer, and saving directory.
    The saving directory is defined by the run_name and save_dir
    arguments of config.writer and config.trainer, respectively.

    Args:
        config (DictConfig): hydra config for the current experiment.
    Returns:
        logger (Logger): logger that logs output.
    """
    save_dir = training_output(
        ROOT_PATH / config.trainer.save_dir, config.writer.run_name
    )
    saving_init(save_dir, config)

    if config.trainer.get("resume_from") is not None:
        setup_logging(save_dir, append=True)
    else:
        setup_logging(save_dir, append=False)
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)

    return logger
