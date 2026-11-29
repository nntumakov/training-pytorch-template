from contextlib import ExitStack
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.experiments.cli import print_metrics
from src.experiments.evaluation import evaluate, flatten_metrics
from src.logger import BaseWriter
from src.logger.events import EventValue, run_stage
from src.logger.runtime import run_file, run_logger, writer_session
from src.utils.io import ROOT_PATH


@hydra.main(version_base=None, config_path="configs", config_name="inference")
def main(config: DictConfig) -> None:
    context: dict[str, EventValue] = {}
    with run_logger("inference", context=context) as logger, ExitStack() as resources:
        with run_stage(logger, "setup"):
            settings = config.inferencer
            save_name: str | None = settings.save_path
            output = (
                ROOT_PATH / "data" / "saved" / save_name
                if save_name is not None
                else None
            )
            recipe = config.get("writer")
            writer: BaseWriter | None = None
            if recipe is not None:
                context.update(run=recipe.run_name, run_id=recipe.get("run_id"))
                log_dir = settings.get("log_dir")
                directory = (
                    Path(log_dir)
                    if log_dir is not None
                    else ROOT_PATH / "saved" / "inference" / recipe.run_name
                )
                directory.mkdir(parents=True, exist_ok=True)
                resources.enter_context(run_file(logger, directory))
                metadata = OmegaConf.to_container(config, resolve=True)
                assert isinstance(metadata, dict)
                metadata["_template_workflow"] = "inference"
                writer = instantiate(recipe, logger, metadata)
                resources.enter_context(writer_session(writer, logger, directory))
        metrics = evaluate(config, output_dir=output, logger=logger, writer=writer)
    print_metrics(flatten_metrics(metrics))


if __name__ == "__main__":
    main()
