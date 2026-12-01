import hydra
from omegaconf import DictConfig

from src.experiments import TrainExperiment
from src.experiments.cli import print_metrics


@hydra.main(version_base=None, config_path="configs", config_name="baseline")
def main(config: DictConfig) -> None:
    print_metrics(TrainExperiment(config).run().metrics)


if __name__ == "__main__":
    main()
