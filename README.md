# PyTorch research template

A single-device PyTorch and Hydra template for reproducible training, evaluation, and hyperparameter search. The bundled synthetic classifier runs on CPU and exercises data loading, transforms, metrics, checkpoints, and prediction export. Runs can use Weights & Biases, Comet ML, or local artifacts. Replace the dataset, model, loss, and metrics for your own task.

- `train.py` trains a recipe and selects a checkpoint on validation. A completed checkpoint can be resumed.
- `inference.py` loads fitted weights, evaluates selected splits, and optionally exports predictions.
- `tune.py` uses Optuna to choose a candidate on validation and evaluate it on the final splits.
- `BaseExperiment` defines the Python extension interface. Your experiment fits a model, evaluates that same object, and returns it with its metrics.

For a [minimal Python workflow](docs/core.md), use the same trainer and checkpoint policy with PyTorch, tqdm and your own components.

## Quick start

Use Git, [uv](https://docs.astral.sh/uv/), and Python 3.10–3.12. The commands below select Python 3.12 and use the repository lockfile. Run them from the repository root in a POSIX shell.

```bash
uv sync --locked --extra dev --python 3.12

run_name="smoke-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync train.py datasets=example_onebatchtest writer.mode=disabled \
  "writer.run_name=$run_name" trainer.device=cpu trainer.n_epochs=1 \
  trainer.epoch_len=1 dataloader.num_workers=0

uv run --no-sync inference.py inferencer.device=cpu dataloader.num_workers=0 \
  "inferencer.from_pretrained=saved/$run_name/model_best.pth" \
  "inferencer.save_path=$run_name"
```

Training writes the run snapshot and checkpoints under `saved/<run_name>/`.
Inference prints per-split metrics and saves predictions under
`data/saved/<run_name>/`. This smoke run uses local synthetic data and needs
neither a GPU nor tracking credentials.

## Develop and verify

- [Usage](docs/usage.md) covers environments, Hydra overrides, tracking, resume, and inference.
- [Architecture](docs/architecture.md) describes the batch, metric, and checkpoint contracts.
- [Experiments](docs/experiments.md) shows Python and notebook workflows, comparisons, and Optuna search.
- [Development](docs/development.md) describes code style, pre-commit, and the local acceptance checks.
- [OpenSpec](docs/openspec.md) describes how changes to project behavior are specified and verified.

## Upstream and learning resources

This repository is a fork of [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template),
which builds on [pytorch-template](https://github.com/victoresque/pytorch-template)
and [asr_project_template](https://github.com/WrathOfGrapes/asr_project_template).
The upstream repository includes [Hugging Face](https://github.com/Blinorot/pytorch_project_template/tree/hf_main),
[image classification](https://github.com/Blinorot/pytorch_project_template/tree/example/image-classification),
and [speech recognition](https://github.com/Blinorot/pytorch_project_template/tree/example/asr) branches.

- [HSE Deep Learning in Audio course](https://github.com/markovka17/dla)
- [LauzHack R&D Coding seminar](https://youtu.be/PE1zaW5it_A) on experiment logging and reproducibility
- [PyTorch basics](https://github.com/markovka17/dla/tree/2024/week01/intro_to_pytorch)
- [Python development tips](https://github.com/ebezzam/python-dev-tips)

See [CITATION.cff](CITATION.cff) for upstream attribution and [LICENSE](LICENSE) for the MIT license.
