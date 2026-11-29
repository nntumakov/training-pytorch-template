# Designing and comparing experiments

Use the synthetic example to check wiring. Use a frozen data version and a task-relevant benchmark to evaluate changes.

## Set up a comparison

1. Define the question, baseline, primary validation metric, optimization budget, and experimental factor. For an ablation, keep all unrelated config values fixed.
2. Fix the train, validation, and test splits by persistent sample identifiers. Fit transforms and preprocessing statistics on training data. Select settings and checkpoints using validation, and evaluate the chosen model on test once the selection is fixed.
3. Choose seeds before running and record which seed controls data generation, split production, and training. Repeat the baseline and variant on the same set of seeds when reporting variance.
4. Compare at the same budget. In the template, `trainer.epoch_len` counts attempted batches. The scheduler advances with successful optimizer steps. With `trainer.epoch_len=null`, an epoch is one pass through the training loader. Changing batch size, dropped examples, step count, or augmentation changes the comparison.
5. Use a unique run name for each configuration and seed. Record model and data versions, split IDs, CLI overrides, code state, lockfile, and relevant device and package versions. Record the exact evaluated checkpoint and metric reduction with the result.

## Run an ablation

Start with a short CPU pass, then choose the settings and device for the actual comparison. For a local Hydra sweep, assign a distinct name per job. This runs a two-job smoke sweep over learning rates using the built-in launcher.

```bash
sweep_name="lr-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync train.py -m datasets=example_onebatchtest writer.mode=disabled \
  trainer.device=cpu trainer.n_epochs=1 trainer.epoch_len=1 \
  dataloader.num_workers=0 optimizer.lr=0.0003,0.001 \
  "writer.run_name=${sweep_name}-"'${hydra:job.num}'
```

Each job has its own run directory. Hydra's launcher outputs are separate from the training artifacts. The quoted literal `${hydra:job.num}` is resolved by Hydra. Use the resulting concrete run name when loading or resuming a job outside the sweep. Compare final validation metrics and explain selection criteria; use a fresh inference output directory per evaluated model. Inference prints split metrics to stdout, which can be redirected to a file for comparisons.

## Reproducibility and provenance

- `uv.lock` pins dependencies for a supported Python and platform. Record `uv run --no-sync python --version`, PyTorch and CUDA versions, the device, and driver if they affect the comparison.
- The initial run config, Git commit, and diff are kept under `saved/<run_name>/`. Commit or stage relevant files before a recorded run so new files appear in the Git snapshot. Record the resolved Hydra config when using interpolations that depend on the invocation or environment. Keep credentials out of config and artifacts.
- The template seeds PyTorch, NumPy, and Python. DataLoader workers derive their seeds from PyTorch. Set `PYTHONHASHSEED` before starting Python if your own logic relies on hash-order reproducibility. Seed control does not guarantee identical results across hardware or runtime versions.
- Fresh synthetic splits use a generator derived from the run seed and split name. Existing synthetic files are reused by name. For a sweep comparing model seeds on identical data, prepare and reuse the same data. For a sweep changing synthetic data, use explicit split names per dataset version and record the generation seed.
- Resume restores model weights, compatible loss, optimizer and scheduler state, and monitoring state for the same monitor. The resumed run starts after the saved epoch. Record the checkpoint when comparing runs because the next batch can differ from an uninterrupted run. If the monitor changes, the new metric starts with a fresh best value and patience count.

## Which metric is being compared?

Training logs are cumulative within the current epoch. Validation and test metrics are per partition. Stateful metrics such as macro accuracy use predictions across the entire partition, and the example losses weight the per-batch mean by the number of labels. If reported losses share a different denominator, expose its count in the batch and set `trainer.loss_weight_key`. Use matching reductions and report the sample counts. Test predictions follow loader order, so carry stable sample IDs through export when joining predictions back to source examples.

## Read the plots

Completed training runs emit plots and epoch history through the configured writer. `writer=local` uses the filesystem. The bundled W&B and Comet recipes use `ComposedLogger` with a local destination and an SDK adapter.

- `loss.png` shows training and validation losses by epoch.
- `metrics.png` shows the other tracked training and validation metrics.
- `optimizer.png` shows end-of-epoch learning rates and the training gradient norm.
- `history.json` contains the epoch-level values used for the plots.

The local destination saves these files and appends step-level scalar events to `metrics.jsonl`. `writer=wandb writer.mode=disabled` leaves the local destination active. An SDK writer receives plots as images. A resumed run redraws the plots from the history stored in its starting checkpoint and the epochs it completes. Older checkpoints start a new plot history from the first resumed epoch.

## Write a custom experiment

Subclass `BaseExperiment[ModelT]`. Implement `_fit()` to produce the fitted
model and `_evaluate(model)` to compute its final metrics. Both methods can use
ordinary Python. This example fits two offsets on different data and evaluates
their ensemble on one held-out observation.

```python
from collections.abc import Callable, Mapping
from statistics import mean

from src.experiments import BaseExperiment


class OffsetEnsemble(BaseExperiment[Callable[[float], float]]):
    def _fit(self) -> Callable[[float], float]:
        offsets = [mean(values) for values in [(1, 3), (5, 7)]]
        return lambda value: mean(value + offset for offset in offsets)

    def _evaluate(self, model: Callable[[float], float]) -> Mapping[str, float]:
        return {"absolute_error": abs(model(1) - 5)}


result = OffsetEnsemble().run()
assert result.metrics == {"absolute_error": 0.0}
assert result.model(2) == 6
```

## Run the built-in workflows from Python

Compose recipes from the repository's config directory. The composition context
can close before training begins. In a notebook outside the repository root,
replace `Path.cwd()` with the repository path.

```python
from pathlib import Path

from hydra import compose, initialize_config_dir

from src.experiments import TrainExperiment

root = Path.cwd()
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    training = compose(
        "baseline",
        overrides=[
            "datasets=example_onebatchtest",
            "trainer.device=cpu",
            "trainer.n_epochs=1",
            "trainer.epoch_len=1",
            "dataloader.num_workers=0",
            "writer.mode=disabled",
        ],
    )

experiment = TrainExperiment(training, output_dir=root / "saved/notebook-baseline")
result = experiment.run()
print(result.metrics)
model = result.model
```

The result contains the fitted model used for final evaluation and flat metrics
named `<split>_<metric>`. `experiment.checkpoint` identifies the saved weights.
Training defaults to a final evaluation on the recipe's non-training splits.
Pass a separate inference recipe as `evaluation` when using a different dataset
or evaluation configuration, and select its partitions with `final_splits`.
Each call builds fresh components. Use distinct output directories for separate
training runs, or set `trainer.resume_from` for a completed checkpoint.

## Tune hyperparameters with Optuna

```bash
uv sync --locked --extra dev --extra tuning
uv run --no-sync tune.py output_dir="saved/tuning-$(date +%Y%m%d-%H%M%S)"
```

The preset runs two short CPU trials, selects by validation macro accuracy,
and evaluates the selected model on test once. Edit `configs/tuning.yaml` to
set the budget, sampler seed, recipes, objective and search space. Search
entries use existing dotted scalar config paths and support `float`, `int`,
and `categorical` distributions. Numeric entries take `low`, `high`, and
optional `log`. Categorical entries take `choices`. Run identity, training
seed, initialization, datasets and metric definitions are fixed for a study.
Use an inference metric name or a loss listed in `writer.loss_names` as the
objective. For example, `metric=loss direction=minimize` ranks by validation
loss from each trial's selected checkpoint. An empty validation split fails
the trial.

In the same Python session as above:

```python
from src.experiments import OptunaExperiment

with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    evaluation = compose(
        "inference",
        overrides=[
            "inferencer.device=cpu",
            "dataloader.num_workers=0",
        ],
    )

study = OptunaExperiment(
    training,
    evaluation,
    space={"optimizer.lr": {"type": "categorical", "choices": [0.0001, 0.001]}},
    metric="MulticlassAccuracy",
    direction="maximize",
    n_trials=2,
    sampler_seed=1,
    final_splits=("test",),
    output_dir=root / "saved/notebook-study",
)
result = study.run()
print(study.winner, result.metrics)
```

Candidates call `TrainExperiment.fit()` for the selected model, checkpoint and
validation score. Only the study winner enters the configured final evaluator.
Validation metrics can use fields produced by the criterion during fitting.

`study.trials` and `study.winner` report the selection evidence. `result.metrics`
reports final evaluation of `result.model`. A persisted study keeps trial
checkpoints and atomically updates its selection journal, `study.json`, after
each finished candidate. Passing `output_dir=None`
uses temporary trial storage and keeps the fitted winner and history in memory.
Failed candidates consume budget.

Configure `study_writer` as a Hydra writer factory, or pass
`study_writer_factory` from Python. Writers that support JSON artifacts also
receive the journal. With a qualifying trial, the study sends
`plots/objective.png` to its writer with validation
scores and the running best score. Individual trial directories contain the
usual training output for each trial's configured writer.
