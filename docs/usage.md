# Running experiments

Run commands from the repository root in a POSIX shell. Install Git for run snapshots and test fixtures, and [uv](https://docs.astral.sh/uv/) for the locked environment. The supported Python versions are 3.10, 3.11, and 3.12.

```bash
uv sync --locked --extra dev --python 3.12
```

The default uv environment is `.venv/`. The `dev` extra installs the tools used in the [development checks](development.md#verification). Add `--extra tuning` to the sync command when you use Optuna. Commands below use `uv run --no-sync` to reuse the environment selected by the locked sync. Run the sync again when you change Python versions, dependency metadata, or extras.

For a pip-based environment, create and activate a virtual environment with a supported Python and run `python -m pip install -e '.[dev]'` or `python -m pip install -e '.[dev,tuning]'`. Run the scripts and development tools with that environment active. Pip resolves dependencies from `pyproject.toml` independently of `uv.lock`.

Hydra reads `configs/baseline.yaml` for `main.py` and training, `configs/inference.yaml` for inference, and `configs/tuning.yaml` for search. Use `-cn NAME` to select another top-level config and `group=name` or `key=value` to override settings.

```bash
uv run --no-sync train.py --cfg job --resolve
uv run --no-sync inference.py --cfg job --resolve
uv run --no-sync tune.py --cfg job --resolve
```

## Launch a configured experiment

```bash
uv run --no-sync main.py --cfg job --resolve
uv run --no-sync main.py -cn tuning n_trials=2
```

To launch your own experiment, set `experiment._target_` in a Hydra recipe and
select it with `main.py -cn NAME`. The target is a class or factory that accepts
the composed `DictConfig` as its first argument and creates a `BaseExperiment`.
Other keys under `experiment` are keyword arguments. The launcher calls
`run()` and prints its metrics. Your experiment controls when it instantiates
the other recipe nodes.

Bundled recipes keep Hydra's configuration snapshot under `.hydra/`.
Application diagnostics use stderr and, when a workflow has a run directory,
`info.log`. A custom recipe can use the same Hydra setup by adding
`override hydra/job_logging: none` and `override hydra/hydra_logging: stderr` to
its defaults.

## Device selection

`trainer.device` and `inferencer.device` accept `auto`, `cpu`, and explicit PyTorch device strings such as `cuda:0`. The example metrics follow that selection unless `metrics.device` is overridden. For CUDA runs, verify the installed wheel using an actual kernel.

```bash
uv run --no-sync python -c 'import torch; x = torch.ones((2, 2), device="cuda"); print(x @ x)'
```

The lockfile pins PyTorch 2.2.0 and torchvision 0.17.0. The Linux environment can install CUDA libraries alongside PyTorch even when running on CPU. The CPU smoke run needs no CUDA driver. A visible GPU can require a newer wheel, for example an NVIDIA Blackwell card reporting `sm_120`. If the kernel is unavailable, use the explicit CPU settings below or choose compatible PyTorch and torchvision versions together and regenerate the lockfile for that experiment.

## CPU smoke run

This runs one optimizer step and one validation batch on synthetic vectors. W&B is disabled, so the run needs no tracker credentials. Pick a fresh name each time. The example below uses a shell variable to pass the same name to both commands.

```bash
run_name="smoke-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync train.py datasets=example_onebatchtest writer.mode=disabled \
  "writer.run_name=$run_name" trainer.device=cpu trainer.n_epochs=1 \
  trainer.epoch_len=1 dataloader.num_workers=0

uv run --no-sync inference.py inferencer.device=cpu dataloader.num_workers=0 \
  "inferencer.from_pretrained=saved/$run_name/model_best.pth" \
  "inferencer.save_path=$run_name"
```

Training writes `config.yaml`, the Git snapshot, `info.log`, and checkpoints under `saved/<run_name>/` with the default `trainer.save_dir`. Inference prints metrics for `val` and `test` and writes 15 prediction files per partition to `data/saved/<run_name>/` on a fresh synthetic dataset. Each file contains the predicted class and label as CPU tensors.

The synthetic data are suitable for checking wiring and execution. The random labels yield no meaningful benchmark. Each named split caches its generated examples under `data/example/<name>/`. Use a new split name if you change generation parameters or want a fresh generation seed.

## Training and resuming

The baseline runs on the automatically selected CPU or CUDA device and tracks results with W&B. Use `writer=local` to record metrics, plots, and artifacts on disk. The W&B and Comet presets compose a local logger with the selected backend. Set `writer.mode=offline` for W&B offline mode or `writer.mode=disabled` to leave only the local logger active in the W&B preset. Select Comet with `writer=cometml` and configure its credentials separately. `writer.log_checkpoints=true` enables artifact logging through the selected adapter. Give each run a distinct `writer.run_name`. Setting `trainer.override=true` replaces a recognized template run for that name. The name must resolve inside `trainer.save_dir`. A training invocation holds the directory lock until it closes its writer.

The baseline evaluates `val` during training. It uses `val_MulticlassAccuracy` to pick `model_best.pth` and to count epochs without improvement. Numbered checkpoints are saved at `trainer.save_period`, on normal completion, and on early stopping. Each file is published atomically. Use a numbered checkpoint to continue from a particular saved epoch.

```bash
uv run --no-sync train.py datasets=example_onebatchtest writer.mode=disabled \
  "writer.run_name=$run_name" trainer.device=cpu trainer.n_epochs=2 \
  trainer.epoch_len=1 trainer.resume_from=checkpoint-epoch1.pth \
  dataloader.num_workers=0
```

Supply the same experiment settings or deliberately override them. `trainer.n_epochs` is the total epoch target. Resume uses the same run ID, starts after the saved epoch, and records its invocation under `resume-*/` in the run directory. On interruption, continue from an existing completed checkpoint. The template does not capture RNG state or a sampler cursor, so a resumed trajectory may differ from an uninterrupted one. If the effective optimizer or scheduler settings differ, both are initialized from the new config. Keep the resume checkpoint inside its run directory. New checkpoints record resolved compatibility settings alongside the original recipe. If the monitored metric changes, its best value and patience count start fresh. When resuming from an earlier epoch, keep the numbered checkpoint for its selected best epoch if `model_best.pth` now points to a later epoch. If those weights are unavailable and the score does not improve, the run logs a warning and evaluates its latest weights. After a successful fit, `model_best.pth` contains the weights actually selected, including this fallback.

For transfer to a new run, give it a new name and use `+trainer.from_pretrained=<path>`. This initializes model weights before training with a fresh optimizer and scheduler. Choose either this setting or `trainer.resume_from`. Load checkpoints from trusted sources because a full training checkpoint includes a serialized config.

## Inference

- Use the model config that matches the checkpoint. Override `inferencer.from_pretrained` to evaluate a particular numbered or best checkpoint. Relative checkpoint paths are interpreted from the working directory. Use an absolute path if Hydra changes it.
- Use `'inferencer.splits=[test]'` to select a partition, `inferencer.save_path=null` for metrics only and `'metrics.inference=[]'` for export without metrics. The example exporter expects labels. Adapt the exporter for unlabeled data.
- The classification exporter replaces numbered predictions for the evaluated splits and removes surplus numbered files after a successful shorter evaluation. Other files and unevaluated partitions stay in the output directory. An empty selected partition raises an error.
- For a combined evaluation of validation and test, use the default `datasets=example_eval`. For a real experiment, put the intended held-out splits in an evaluation config.
- Pass `writer=local` or `writer=mlflow` to track standalone inference. Set `inferencer.log_dir` to override its default log directory under `saved/inference/<run_name>/`. Prediction export still uses `inferencer.save_path`.

## Track a run with MLflow

```bash
uv sync --locked --extra dev --extra mlflow
uv run --no-sync train.py writer=mlflow writer.run_name=mlflow-smoke \
  datasets=example_onebatchtest trainer.device=cpu trainer.n_epochs=1 \
  trainer.epoch_len=1 dataloader.num_workers=0 writer.log_checkpoints=true
```

Use `writer=mlflow` for MLflow and `writer=local` for local experiment output.
Configure `ComposedLogger` with the destinations your run needs. With a local writer, look in
`events.jsonl` for structured records including invocation and stage context.
MLflow exposes those records under the run's `events/` artifacts.
The workflow writes training checkpoints and `info.log` to its run directory.

Set `writer.tracking_uri` or `MLFLOW_TRACKING_URI` to select the server. The fallback is the local SQLite database `mlflow.db`. Set `writer.experiment_name` to choose the experiment and `writer.artifact_location` to set the storage URI when creating it. The writer stores its association in `mlflow-run.json`, with additional tracking destinations or experiments recorded under `mlflow-runs/`. Resume reuses each training association for its original destination and experiment. Standalone inference writes `mlflow-inference-run.json` and uses `mlflow-inference-runs/` for additional destinations. Existing training associations retain their filenames.

The extra installs the tracking client and the local SQLite dependencies. Use a separate MLflow server installation if you need its browser UI.

In Python, build the composition inside a writer factory. The experiment owns
the resulting writer through final evaluation. Pass the resolved configuration
to MLflow to preserve the run association on resume.

```python
from src.experiments import TrainExperiment
from src.logger import ComposedLogger, LocalLogger, MLflowLogger


def create_writer(logger, project_config):
    return ComposedLogger(
        MLflowLogger(
            logger,
            project_config,
            run_name=project_config["writer"]["run_name"],
            run_id=project_config["writer"]["run_id"],
        ),
        LocalLogger(),
    )


result = TrainExperiment(config, writer_factory=create_writer).run()
```

## Common settings

| Setting | What it controls |
| --- | --- |
| `trainer.n_epochs`, `trainer.epoch_len` | Total epoch target and attempted batches per epoch. Null epoch length uses the loader length. |
| `optimizer.lr`, `lr_scheduler` | Initial learning rate and per-optimizer-step scheduling. Use `lr_scheduler=null` to disable scheduling. For loader-length epochs with baseline StepLR, set `lr_scheduler.step_size` explicitly. |
| `trainer.monitor`, `trainer.early_stop` | Selection in the form `max val_MulticlassAccuracy`, `min val_loss`, or `off`. Patience counts epochs without strict improvement. A nonpositive patience disables early stopping. |
| `trainer.log_step`, `trainer.save_period` | Batch logging cadence and numbered checkpoint cadence, respectively. Use positive integers. |
| `+trainer.max_grad_norm`, `trainer.skip_oom` | Optional gradient clipping and opt-in skipping of CUDA OOM before optimizer updates. Skips clear partial gradients. OOM during optimization or reporting fails the run. |
| `dataloader.batch_size`, `dataloader.num_workers` | Shared loader settings. Training drops the last incomplete batch and requires at least one full batch. Evaluation keeps incomplete batches. |
| `trainer.seed`, `inferencer.seed` | Entry point RNG seed, including first generation of synthetic splits. |
| `trainer.loss_weight_key` | Optional scalar batch field for weighting all reported loss means. The default uses label count when available and one per batch otherwise. |

## Adapting the example

1. Add your dataset and split config. If examples change shape or use variable lengths, implement the corresponding collate logic in `src/datasets/utils/collate.py` and update `trainer.device_tensors` and `inferencer.device_tensors`.
2. Add a model and loss with matching batch keys. Return the total differentiable loss as `loss` and list reportable losses in `writer.loss_names`.
3. Register metrics and choose a validation monitor. Implement `PartitionMetric` for metrics that require state across batches.
4. Adapt the example prediction export to your task and verify it on a final short batch before running a full partition.

See [Architecture](architecture.md) for the contracts behind these steps, [Development](development.md) for verification, and [Experiments](experiments.md) for Python workflows and tuning.
