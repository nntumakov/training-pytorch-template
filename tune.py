from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.experiments import OptunaExperiment
from src.utils.io import ROOT_PATH


@hydra.main(version_base=None, config_path="configs", config_name="tuning")
def main(config: DictConfig) -> None:
    training = hydra.compose(config.base_config, list(config.base_overrides))
    evaluation = hydra.compose(
        config.evaluation_config, list(config.evaluation_overrides)
    )
    experiment = OptunaExperiment(
        training,
        evaluation,
        space=config.space,
        metric=config.metric,
        direction=config.direction,
        n_trials=config.n_trials,
        sampler_seed=config.sampler_seed,
        validation_split=config.validation_split,
        final_splits=tuple(config.final_splits)
        if config.final_splits is not None
        else None,
        output_dir=ROOT_PATH / Path(config.output_dir)
        if config.output_dir is not None
        else None,
    )
    result = experiment.run()
    print(f"Winner: {experiment.winner}")
    for name, value in result.metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
