from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, TypedDict

import torch

from src.logger.events import emit_event, run_stage
from src.trainer.abstract import BaseTrainer
from src.trainer.checkpoint import load_weights, resume_checkpoint, write_checkpoint
from src.utils.io import directory_lock


class EpochRecord(TypedDict):
    epoch: int
    training: dict[str, float]
    validation: dict[str, float]
    learning_rates: list[float]


@dataclass(frozen=True)
class FitResult:
    """Selected checkpoint and complete epoch history, including resumed epochs."""

    checkpoint: Path
    selection_score: float | None
    history: list[EpochRecord]


def _monitor(value: str) -> tuple[str, str] | None:
    if value == "off":
        return None
    parts = value.split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in {"min", "max"}:
        raise ValueError("trainer.monitor must be 'off' or '<min|max> <metric>'")
    return parts[0], parts[1]


def compatibility_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Select the recipe fields that govern state restoration."""
    sections = ("model", "optimizer", "lr_scheduler", "loss_function")
    values = {key: config.get(key) for key in sections}
    values["monitor"] = config["trainer"].get("monitor", "off")
    return values


def _saved_settings(state: dict[str, Any]) -> dict[str, Any]:
    return (
        state["resolved_settings"]
        if "resolved_settings" in state
        else compatibility_settings(state["config"])
    )


def _owns_checkpoint(trainer: BaseTrainer, state: dict[str, Any]) -> bool:
    current_id = trainer.config["writer"].get("run_id")
    saved_id = state["config"].get("writer", {}).get("run_id")
    return current_id is None or saved_id is None or current_id == saved_id


def _restore(
    trainer: BaseTrainer, path: Path, current: dict[str, Any]
) -> dict[str, Any]:
    trainer.logger.info("Loading checkpoint: %s", path)
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    if not _owns_checkpoint(trainer, state):
        raise ValueError("Checkpoint belongs to a different training run")
    saved = _saved_settings(state)
    if saved["model"] != current["model"]:
        trainer.logger.warning("Model configuration differs from the checkpoint")
    compatible = (
        saved["optimizer"] == current["optimizer"]
        and saved["lr_scheduler"] == current["lr_scheduler"]
    )
    if not compatible:
        trainer.logger.warning(
            "Optimizer or scheduler configuration changed; using fresh state"
        )
    criterion_compatible = saved["loss_function"] == current["loss_function"]
    if not criterion_compatible:
        trainer.logger.warning(
            "Loss configuration changed; using fresh criterion state"
        )
    trainer.load_state_dict(
        state, restore_optimizer=compatible, restore_criterion=criterion_compatible
    )
    return state


def fit(trainer: BaseTrainer, directory: Path) -> FitResult:
    """Run an assembled trainer and leave its model at the selected weights.

    Use a fresh directory or set trainer.resume_from to a checkpoint inside it.
    The caller owns the writer and supplies the component settings for resume.
    """
    config = trainer.config
    settings = config["trainer"]
    monitor = _monitor(settings.get("monitor", "off"))
    if settings["n_epochs"] < 1 or settings["save_period"] < 1:
        raise ValueError("n_epochs and save_period must be positive")
    if settings.get("from_pretrained") is not None:
        raise ValueError("Load initial weights before calling fit")
    resolved = compatibility_settings(config)
    for name, component in (
        ("model", trainer.model),
        ("optimizer", trainer.optimizer),
        ("lr_scheduler", trainer.lr_scheduler),
        ("loss_function", trainer.criterion),
    ):
        if name not in config and component is not None:
            cls = type(component)
            resolved[name] = f"{cls.__module__}.{cls.__qualname__}"

    directory = directory.resolve()
    with directory_lock(directory, blocking=False):
        if settings.get("resume_from") is None:
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / "model_best.pth").exists() or any(
                directory.glob("checkpoint-epoch*.pth")
            ):
                raise FileExistsError(
                    "Use a fresh directory or set trainer.resume_from"
                )
        return run_epochs(trainer, directory, monitor, resolved)


def run_epochs(
    trainer: BaseTrainer,
    directory: Path,
    monitor: tuple[str, str] | None,
    resolved_settings: dict[str, Any],
) -> FitResult:
    """Apply the common checkpoint policy after the caller has prepared the run."""
    config = trainer.config
    settings = config["trainer"]
    best_path = directory / "model_best.pth"
    selected: Path | None = None
    best_epoch: int | None = None
    stale = 0
    best = 0.0 if monitor is None else float("inf" if monitor[0] == "min" else "-inf")
    start = 1
    latest: Path | None = None
    history: list[EpochRecord] = []
    if (resume_from := settings.get("resume_from")) is not None:
        latest = resume_checkpoint(directory, resume_from)
        with run_stage(trainer.logger, "checkpoint.restore", checkpoint=str(latest)):
            state = _restore(trainer, latest, resolved_settings)
        start = state["epoch"] + 1
        history = [
            record
            for record in state.get("epoch_history", ())
            if record["epoch"] < start
        ]
        emit_event(
            trainer.logger,
            "fit.resumed",
            start_epoch=start,
            checkpoint=str(latest),
        )
        if (
            monitor is not None
            and _monitor(_saved_settings(state)["monitor"]) == monitor
        ):
            best, stale = state["monitor_best"], state.get("not_improved_count", 0)
            best_epoch = state.get("best_epoch")
            if best_epoch is None and "not_improved_count" in state:
                best_epoch = state["epoch"] - stale
            if isfinite(best) and best_epoch == state["epoch"]:
                selected = latest
            elif isfinite(best):
                candidates = [best_path]
                if best_epoch is not None:
                    candidates.append(directory / f"checkpoint-epoch{best_epoch}.pth")
                for path in candidates:
                    if not path.is_file() or not path.resolve().is_relative_to(
                        directory.resolve()
                    ):
                        continue
                    prior = torch.load(path, map_location="cpu", weights_only=False)
                    epoch = prior["epoch"]
                    matches = (
                        _owns_checkpoint(trainer, prior)
                        and epoch < start
                        and (best_epoch is None or epoch == best_epoch)
                        and prior["monitor_best"] == best
                        and _monitor(_saved_settings(prior)["monitor"]) == monitor
                    )
                    del prior
                    if matches:
                        selected, best_epoch = path, epoch
                        break
            if isfinite(best) and selected is None:
                trainer.logger.warning(
                    "Previous best weights are unavailable for this resume"
                )
        del state

    patience = settings.get("early_stop", 0)
    for epoch in range(start, settings["n_epochs"] + 1):
        training = trainer.train_epoch(epoch)
        validation = trainer.validate(epoch)
        logs = {**training, **validation}
        history.append(
            {
                "epoch": epoch,
                "training": {
                    name: value for name, value in training.items() if isfinite(value)
                },
                "validation": {
                    name: value for name, value in validation.items() if isfinite(value)
                },
                "learning_rates": [
                    float(group["lr"]) for group in trainer.optimizer.param_groups
                ],
            }
        )
        trainer.logger.info("Epoch %d: %s", epoch, logs)
        improved = False
        if monitor is not None:
            direction, name = monitor
            score = logs.get(name)
            if score is None:
                trainer.logger.warning("Metric %r missing; disabling selection", name)
                monitor = None
            else:
                improved = isfinite(score) and (
                    score < best if direction == "min" else score > best
                )
                if improved:
                    best, stale, best_epoch = score, 0, epoch
                else:
                    stale += 1
        stop = monitor is not None and patience > 0 and stale >= patience
        save_last = (
            epoch % settings["save_period"] == 0
            or epoch == settings["n_epochs"]
            or stop
        )
        if improved or save_last:
            checkpoint = {
                **trainer.state_dict(),
                "epoch": epoch,
                "monitor_best": best,
                "not_improved_count": stale,
                "best_epoch": best_epoch,
                "epoch_history": history,
                "config": config,
                "resolved_settings": resolved_settings,
            }
            paths = []
            if improved:
                paths.append(best_path)
                selected = best_path
            if save_last:
                latest = directory / f"checkpoint-epoch{epoch}.pth"
                paths.append(latest)
            for path in paths:
                with run_stage(
                    trainer.logger,
                    "checkpoint.write",
                    epoch=epoch,
                    checkpoint=path.name,
                ):
                    write_checkpoint(checkpoint, path)
                emit_event(
                    trainer.logger,
                    "checkpoint.saved",
                    epoch=epoch,
                    checkpoint=path.name,
                )
            if config["writer"].get("log_checkpoints", False):
                for path in paths:
                    trainer.writer.add_checkpoint(str(path), str(directory.parent))
        if stop:
            emit_event(trainer.logger, "fit.early_stop", epoch=epoch, patience=patience)
            break

    assert latest is not None
    selection_score = None
    if monitor is not None and selected is not None:
        with run_stage(trainer.logger, "weights", source=str(selected)):
            load_weights(trainer.model, selected)
        selection_score = best
    else:
        selected = latest
    if selected != best_path:
        write_checkpoint(selected, best_path)
        if config["writer"].get("log_checkpoints", False):
            trainer.writer.add_checkpoint(str(best_path), str(directory.parent))
    emit_event(trainer.logger, "checkpoint.selected", checkpoint=selected.name)

    if history:
        add_json = getattr(trainer.writer, "add_json", None)
        if add_json is not None:
            add_json("plots/history", history)

    return FitResult(selected, selection_score, history)
