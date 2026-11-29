import hydra
from omegaconf import DictConfig

from src.experiments import TrainExperiment


@hydra.main(version_base=None, config_path="configs", config_name="baseline")
def main(config: DictConfig) -> None:
    result = TrainExperiment(config).run()
    for name, value in result.metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
