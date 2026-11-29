import hydra
from omegaconf import DictConfig

from src.experiments.evaluation import evaluate, flatten_metrics
from src.utils.io import ROOT_PATH


@hydra.main(version_base=None, config_path="configs", config_name="inference")
def main(config: DictConfig) -> None:
    settings = config.inferencer
    save_name: str | None = settings.save_path
    output = ROOT_PATH / "data" / "saved" / save_name if save_name is not None else None

    for name, value in flatten_metrics(evaluate(config, output_dir=output)).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
