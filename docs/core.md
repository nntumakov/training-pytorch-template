# Training with PyTorch and tqdm

Use the Python entry point when a task supplies its own modules, loaders and settings. It shares the epoch loop, checkpoint format and validation policy with the Hydra workflow.

## Check the minimal environment

Run these commands at the repository root. The separate environment keeps the full development installation intact.

```bash
UV_PROJECT_ENVIRONMENT=.core-env uv sync --locked --only-group core --python 3.12
.core-env/bin/python -m unittest tests.integration.test_portable_core -v
```

The group installs PyTorch, tqdm and their dependencies. The checkout provides `src`. PyTorch 2.2 may warn that NumPy is absent on import. The CPU example uses tensors throughout. The full environment remains the default for the Hydra CLI, plots, media adapters and tuning.

## Fit a task

The [runnable example](../tests/integration/test_portable_core.py) defines a padded dataset, model, masked loss, partition metric, trainer and source-only inference step. To try its components with a new output directory, run the following in Python from the project root.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from src.trainer import fit
from tests.integration.test_portable_core import assemble

with TemporaryDirectory() as root:
    directory = Path(root) / "run"
    trainer = assemble(directory, epochs=2)
    try:
        result = fit(trainer, directory)
        print(result.selection_score, result.history[-1]["validation"])
    finally:
        trainer.writer.close()
```

For a real task, replace `assemble` with your own function. Pass the model and criterion on the target device, optimizer, scheduler, training and validation loaders, metrics, logger and writer to `Trainer`. Give it a plain mapping, for example one loaded with `json.load`.

```json
{
  "trainer": {
    "device_tensors": ["src", "valid"],
    "loss_weight_key": "valid",
    "monitor": "min val_loss",
    "n_epochs": 5,
    "save_period": 1
  },
  "writer": {"loss_names": ["loss"]}
}
```

- Pass `epoch_len`, `batch_transforms` and `skip_oom` directly to the trainer when needed. The caller controls seeds, device placement, loader order and writer lifetime.
- Use `LocalLogger(directory=directory)` for scalar JSON lines, text and history. The portable entry point locks the directory during fitting and refuses to overwrite existing checkpoints on a fresh run. Choose a unique directory for each trial.
- Use `DataLoader(..., collate_fn=pad)` for variable lengths. Set `valid` to a positive scalar integer tensor counting the elements in a batch mean. The tracker uses that count when combining losses across batches.
- Override `Trainer.forward_batch` and call `super().forward_batch(batch)` to extend the model and loss step. In validation, add generated predictions to the batch for a `PartitionMetric`. Keep test data out of training. For unlabeled test examples, implement `BaseInferencer.process_batch` and set `inferencer.device_tensors` to the available keys.
- For Hydra, keep the same trainer and supply `trainer.factory`. Set `dataloader.collate_fn` to a Hydra target with `_partial_: true` for a function that takes a list of samples. Without that key, the loader uses the example collator.

## Resume or export

`fit` leaves the selected weights in `trainer.model`. Its result contains `checkpoint`, `selection_score` and `history`. To continue, reconstruct the components, set `trainer.resume_from` to a numbered checkpoint in the same directory and increase `trainer.n_epochs` to the total desired epoch count.

Record the settings that identify your components under `model`, `loss_function`, `optimizer` and `lr_scheduler`. For omitted sections the portable runner compares class names, so it cannot detect changed hyperparameters within the same class. Restoring the optimizer and scheduler requires matching settings for both. A changed loss starts with fresh criterion state. Resume starts after a completed epoch and does not preserve the sampler cursor or random state.

Load full checkpoints only from trusted runs. Their serialized settings must be importable in the receiving environment. When moving a model from Hydra to a minimal environment, save `torch.save(model.state_dict(), path)` in the original environment and use `src.trainer.checkpoint.load_weights` in the new one.
