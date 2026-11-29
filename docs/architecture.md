# Architecture

## Composition and execution

`train.py`, `inference.py`, and `tune.py` are the CLI entry points. Hydra composes recipes from `configs/`. The training and evaluation workflows resolve the device, set the seed, and instantiate components. The training runtime uses plain PyTorch on one device. The baseline scheduler advances once per optimizer update. For loader-length epochs with `trainer.epoch_len=null`, give the baseline StepLR an explicit integer `lr_scheduler.step_size` or select a suitable scheduler.

`BaseExperiment[ModelT].run()` calls `_fit() -> ModelT` and passes the same object
to `_evaluate(model) -> Mapping[str, float]`. It returns an
`ExperimentResult[ModelT]` containing both. Custom experiments choose how to fit
and evaluate their model and can return any model type. `TrainExperiment`
controls epochs, model selection, early stopping, and checkpoint policy.
`BaseTrainer` executes training and validation passes and exposes runtime state,
while `Trainer` owns the task-specific batch step. `OptunaExperiment` fits fresh
candidates, compares their validation scores, and evaluates the selected model
on the final splits. It retains trial history separately from final metrics.

`Inferencer` runs evaluation on supplied weights and supports standalone
checkpoint loading. Evaluation switches the model to eval mode and runs without
gradients. Training and inference share batch preparation and weight loading.
Writer adapters implement `BaseWriter` for step and phase, scalar writes,
checkpoint reporting, and close. `TrainExperiment` acquires its writer through
Hydra with a resolved configuration snapshot and closes it when fitting ends.
Adapters release any backend run acquired before a setup failure. All due
checkpoints for a completed epoch are published before artifact reporting.
`Trainer._log_batch` is the example's hook for task-specific
media or sample logging.

## Data and batch contract

`BaseDataset` resolves index records with `path` and `label` into samples with `data_object` and `labels`. The example caches generated tensors and index records on disk, using a per-split generator on a cache miss. `get_dataloaders` applies the shared collate function. The training loader shuffles and drops incomplete batches. Evaluation keeps all examples in dataset order, including when evaluating the `train` split.

Instance transforms run during item loading. Batch transforms run after the configured tensor keys are moved to the target device. They are configured per phase and field. The example then expands the tensor dictionary into model kwargs, adds `logits`, calls the criterion, and adds `loss` and any named loss components. The flat dictionary keeps the example easy to extend, so key names are part of the interfaces of both entry points. Keep model outputs and loss keys distinct from the dataset inputs.

`BaseModel` and `BaseLoss` are PyTorch modules with task-defined forward
arguments and named tensor outputs. The training runtime also accepts
compatible plain `nn.Module` objects. During training, backward uses the
differentiable scalar named `loss`. Inference uses model outputs and metrics.
Training and validation set the mode of both modules. The bundled optimizer
owns model parameters. Custom criteria can keep running state across passes,
and experiments can define their own optimization when they also train
criterion parameters.

## Metrics and evaluation

The trainer and inferencer use `BaseMetricTracker` to update, reset, and read
aggregates. The default `MetricTracker` orders scalar slots before configured
metrics and returns a dictionary snapshot of Python floats. The trainer uses
the same validation snapshot for writer reporting and its return value.

The default tracker weights scalar updates by their supplied count. Example
mean losses use the number of labels in each batch. A recipe can name a scalar
count in the processed batch through `trainer.loss_weight_key`. A plain `BaseMetric`
contributes equally per batch. For a `PartitionMetric`, the tracker calls
`update` per batch and `compute` when reading a populated result. It resets
state before starting the next partition. `ExampleMetric` wraps TorchMetrics
and accumulates classification counts through this lifecycle. Training metrics
in periodic logs are cumulative within the current epoch.

The baseline uses validation for model selection. The separate inference config includes both validation and test. In the classification export, numbering starts at zero for each partition and advances by actual sample counts. The files are numbered by loader order. For datasets with stable external IDs, propagate those IDs through the batch when adapting the exporter.

## Experiment state

The run directory contains the original composed Hydra config and a Git commit plus working-tree diff. Git does not include untracked files in this diff. Resume writes a new snapshot in the same run directory and retains the original files and run ID. Dataset versions and precise environment details such as CUDA drivers are outside the current snapshot, so capture them when they affect comparison.

Checkpoints contain model weights, criterion state, optimizer and scheduler states, epoch, monitoring state, and config. Resume restores criterion state when the loss recipe is compatible and the checkpoint contains it. Resume restores the monitoring counter when present and when the saved and requested monitors agree. Earlier checkpoints can omit the counter and criterion state. The saved epoch is a completed boundary. In-progress updates between saved epochs and the exact data/RNG sequence are outside the checkpoint contract. Weight-only initialization accepts a bare state dict or a training checkpoint and loads only the model weights.

Hydra's working output directory holds launcher logs and overrides. The training directory holds run snapshots, a text log, and checkpoints. The prediction directory is configured separately. This keeps the saved run and resume path independent of Hydra's timestamps. See [Experiments](experiments.md) for what to record alongside these files.

The specification files under [`openspec/specs/`](../openspec/specs/) describe the behavior that changes should preserve.
