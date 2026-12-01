import hydra
from omegaconf import DictConfig

from src.experiments.cli import create_study_experiment, print_metrics


@hydra.main(version_base=None, config_path="configs", config_name="tuning")
def main(config: DictConfig) -> None:
    print_metrics(create_study_experiment(config).run().metrics)


if __name__ == "__main__":
    main()
