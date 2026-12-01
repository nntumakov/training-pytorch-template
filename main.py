import hydra
from omegaconf import DictConfig

from src.experiments.cli import configured_experiment, print_metrics


@hydra.main(version_base=None, config_path="configs", config_name="baseline")
def main(config: DictConfig) -> None:
    print_metrics(configured_experiment(config).run().metrics)


if __name__ == "__main__":
    main()
