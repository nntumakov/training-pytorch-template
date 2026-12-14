# Developing the template

Start with [Usage](usage.md) for environment setup and the CPU smoke run. [Architecture](architecture.md) describes data flow and lifecycle, and [OpenSpec](openspec.md) describes how to propose and verify changes to observable behavior.

## Find the Code to Change

| Change | Start here | Check alongside it |
| --- | --- | --- |
| Add a recipe or change defaults | `configs/baseline.yaml`, `configs/inference.yaml` and their config groups | Resolved configs, existing overrides, smoke commands |
| Change split definitions or sample fields | `configs/datasets/`, `src/datasets/` | Index format, collate function, transforms, reproducibility |
| Add a model, loss, or metric | `src/model/`, `src/loss/`, `src/metrics/` | Batch keys and tensor shapes, Hydra `_target_`, monitor name |
| Change optimization or validation | `src/trainer/trainer.py`, `src/trainer/abstract.py` | Update count, scheduler timing, model mode, metrics and checkpoints |
| Change weight loading or export | `src/trainer/checkpoint.py`, `src/trainer/inferencer.py` | Legacy checkpoints, incomplete evaluation batches, CPU-portable files |
| Change tracking or run metadata | `src/logger/`, `src/utils/init.py` | Local logging, backend selection, run identity and resume snapshots |
| Change declared behavior | `openspec/specs/`, `tests/`, and relevant guides | Acceptance scenario and normal entry point |

## Add or Adapt a Component

1. Define the sample fields, batch shapes and dtypes at the dataset and collation boundary. For the example, a sample contains a vector and integer label. The collated tensors are `data_object[B, F]` and integer `labels[B]`.
2. Define model output keys and loss inputs. For the example the model returns `logits[B, C]` and cross-entropy uses class IDs in `[0, C)`. Make sure shapes, model class count, dataset label range, and metrics agree. Return a differentiable scalar under `loss` and put the names of other reported losses in `writer.loss_names`.
3. Register components in config groups via Hydra `_target_`. Use an importable Python path. Update package re-exports if the config uses a package-level name. Keep train, validation, and test transform configs consistent with the evaluation protocol.
4. Decide the reduction for each metric. Use a `PartitionMetric` for metrics that aggregate state across batches, or wrap a compatible TorchMetrics metric in the example. Keep metric names unique within their phase and sync the validation name with `trainer.monitor`.
5. Exercise the relevant stage using the intended CLI. If changing the batch contract, run both entry points. For a new exporter, verify the actual file contents and counts on a partition with a short final batch.

Use the current interfaces and type annotations as a starting point. Add a focused regression test when a change can alter metric values, checkpoint state, dataset identity, or predictions. Keep resource-intensive experiments separate from the small suite.

### Extend the runtime

Keep base classes and their contracts in the component package's `abstract.py` module. List public names in the package's `__all__` and import them from the package in callers and Hydra recipes. For example, import `BaseExperiment` from `src.experiments` and `PartitionMetric` from `src.metrics`.

- Implement `BaseWriter` from `src.logger` to record step and phase, scalars, and published checkpoints. The Hydra target or factory receives the process `logging.Logger` and the resolved project config as positional arguments, plus the writer section's configured keyword arguments. Keep `run_name`, `id_length`, `loss_names`, and `log_checkpoints` in the recipe. These keys also configure the training run. The process logger handles diagnostic messages while the writer reports experiment data to a backend.
- Use `BaseModel` from `src.model` and `BaseLoss` from `src.loss` for template modules. Write the forward signature for the task and return a dictionary of named tensors. The trainer invokes both modules through PyTorch, expands the batch into keyword arguments, and merges the model outputs into the batch before invoking the loss. Compatible plain `nn.Module` implementations work with the same recipe. The bundled collator produces `data_object` and `labels`, and the bundled prediction exporter reads `logits` and `labels` when export is enabled. Adapt those boundaries for tasks with a different schema.
- Implement `BaseMetricTracker` from `src.metrics.tracker` to supply custom aggregation. It exposes `reset()`, `update(key, value, n)`, `update_batch(batch)`, `avg(key)`, and `keys()`. Its inherited `result()` returns a new dictionary using the registered key order. Give independent phases fresh stateful metric instances.

Pass `train_metrics` and `evaluation_metrics` when constructing a `Trainer` with custom trackers. `Inferencer` accepts `evaluation_metrics`. Register any reported losses and the training gradient norm in the corresponding tracker. Each validation or inference partition starts with a tracker reset.

Configure `trainer.factory` or `inferencer.factory` as a Hydra target. For
example, set `'trainer.factory={_target_:my_project.CustomTrainer}'` on the CLI.
The target receives the runtime constructor arguments supplied to the bundled
class. Python callers can pass `trainer_factory` and `inferencer_factory` to
`TrainExperiment` and `inferencer_factory` to `evaluate()`. A custom trainer
that can safely recover from an OOM before optimizer updates can signal
`RecoverableBatchOOM` when `skip_oom` is enabled.

For additional model outputs or validation generation, override `Trainer.forward_batch` and keep the optimizer and metric updates in `process_batch`. See the [portable task example](core.md). For a custom training loop step, implement `BaseTrainer._process_training_batch`, or override `Trainer.process_batch` to adapt the bundled implementation. Both training and validation use the same step. The training loop expects a scalar `loss` in the returned batch for its progress log. For a custom inference task, subclass `BaseInferencer` and implement `process_batch` to compute outputs and update the supplied tracker. If the task exports predictions, implement `_prediction_count` to tell the loop how many outputs were written in a batch.

`BaseWriter` implements step, phase, throughput, metric names, scalar batches, and media preparation. To write a new adapter, implement `_write_scalars`, `_write_checkpoint`, and `close`. Add the protected media hooks for the payloads the backend supports. Existing custom writers can implement the public methods directly. The W&B and Comet adapters translate the prepared data into SDK calls.

Use `LocalLogger(directory=...)` for filesystem output and
`ComposedLogger(first, second)` for explicit fan-out. A local writer without a
configured directory binds to the run directory. A custom Hydra writer recipe
can target `src.logger.ComposedLogger` with `_convert_: all` and put each writer
under `writers` as a factory with `_partial_: true`. The composer opens them in order
and closes each acquired destination once in reverse order.

Use `run_stage` from `src.logger.events` for an operation with a start and an
outcome. Set split, epoch, or trial fields on the stage and add result fields
to the mapping it yields. Use `emit_event` for isolated decisions such as
`checkpoint.selected`, and normal `logger.info` or `logger.warning` calls for
diagnostic messages. These all publish through standard Python logging.
`src.logger.runtime` owns the invocation handlers and writer lifecycle.
A writer can implement `add_event(RunEvent)` to retain diagnostics. Its
inherited implementation signals that diagnostics are unsupported, which
produces a warning once per destination for the invocation.

Implement `update`, `compute`, and `reset` on a `PartitionMetric` to produce the scalar reported for the partition. Use a plain `BaseMetric` when one result per batch can be averaged equally. `Trainer._log_batch` receives the current logging batch in training and the last batch plus the actual split name in validation.

The extension example runs a custom loss, a partition metric, and a logging hook together. The model consumes `data_object` and adds `logits`. The loss consumes `logits` and `labels`, returns a differentiable `loss` and an `auxiliary` loss, and emits the count in `observations`. The metric accumulates the number of labels across the partition. Run the example from the repository root.

```bash
uv run --no-sync python -m unittest tests.integration.test_component_wiring.ComponentWiringTest.test_custom_loss_weights_drive_selection_and_partition_hooks
```

Configure `trainer.loss_weight_key=observations` to apply that count to every loss named in `writer.loss_names`. The selected field must contain one positive integer tensor value. With the default setting, reporting weights mean losses by label count when batched labels are present and by one otherwise. Tasks that report losses with different denominators can implement those reductions in their trainer.

## Python documentation style

Ruff formats Python with a target line length of 88 and Python 3.10 as the language baseline. It checks selected pycodestyle rules, Pyflakes diagnostics, and import ordering. Ty checks types against the Python 3.10 baseline. Runtime compatibility is verified separately by running the suite on the supported Python versions.

Use docstrings for contracts and place longer explanations in contributor documentation. The tokenizer check covers top-level Python files and the `src/`, `tests/`, and `tools/` directories, including `.pyi` files and new files in the working tree. Configuration files can use ordinary comments. Hashes in Python strings and docstrings are accepted.

Keep a first-line shebang or a standalone encoding declaration on a line Python recognizes. The checker accepts the plain `# coding: utf-8` form and its Emacs and Vim equivalents. The accepted directives are `# fmt: off`, `# fmt: on`, `# fmt: skip`, `# noqa: F401`, `# ty: ignore[rule]`, and `# type: ignore[code]`. Use real rule codes for the relevant tools. The diagnostic directives accept comma-separated lists. Put explanations in a docstring or in the development guide.

Unittest and the `python-comment-style` pre-commit hook share the checker. Run it directly with `uv run --no-sync python -I tools/check_python_comments.py` or pass specific paths as arguments.

## Verification

Run these local checks from the repository root. The commands use Python 3.12 for the normal development environment. For compatibility verification, run full discovery with `dev,tuning,mlflow` on Python 3.10, 3.11, and 3.12.

```bash
uv sync --locked --extra dev --python 3.12
uv lock --check
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync python -I tools/check_python_comments.py
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync pre-commit run --all-files
```

| Check | Scope |
| --- | --- |
| `uv lock --check` | The dependency metadata agrees with the lockfile. |
| Ruff, ty, Python comment checker | The working tree passes lint, formatting, typing, and comment policy checks. |
| Unittest discovery | Unit tests cover component contracts. Integration tests exercise Hydra composition and Python workflows. End-to-end tests run public scripts in temporary Git checkouts with disabled W&B. |
| Pre-commit | File hooks check whitespace, YAML, TOML, JSON, and other repository hygiene. The Python hooks can fix lint and formatting issues and run the type and comment checks. |
| OpenSpec validation | For changes to declared behavior, validate the change and the main specs in strict mode. This requires Node.js. See [OpenSpec](openspec.md). |

The tests run on CPU with temporary data and no tracking credentials. The `dev` profile skips the Optuna and real MLflow integration tests. Ty permits unresolved optional SDK imports in the adapter and its tests. Install both extras for the full suite, which uses a temporary SQLite tracking database for MLflow.

```bash
uv sync --locked --extra dev --extra tuning --extra mlflow --python 3.12
uv run --no-sync python -m unittest discover -s tests/unit -v
uv run --no-sync python -m unittest discover -s tests/integration -v
uv run --no-sync python -m unittest discover -s tests/e2e -v
uv run --no-sync python -m unittest discover -s tests -v
```

For changes to Hydra wiring, data loading, logging, training, or inference, run the [CPU smoke experiment](usage.md#cpu-smoke-run). Check checkpoint names, resume, metric values, and exported counts as applicable. Use a small task fixture for new data formats.

### Git hooks

Install the commit hook with `uv run --no-sync pre-commit install`. The hook invokes the development tools on `PATH`. Activate `.venv` before running Git, or use `uv run --no-sync git commit` from an unactivated shell. In a pip-based setup, keep that virtual environment active when installing and running the hook.

`--all-files` checks tracked files. To check files before staging them, pass their paths to `uv run --no-sync pre-commit run --files`. The first run can fetch the pinned repository hooks. If Ruff changes files, review the changes and rerun the checks.

The repository defines local checks and a Git hook. Run the full acceptance commands separately from the commit hook.

## Debugging

- Set `HYDRA_FULL_ERROR=1` to get the original exception, and use `--cfg job --resolve` to inspect settings without starting the run. Hydra uses `+key=value` for new keys and `key=value` for existing ones.
- Run with CPU and `dataloader.num_workers=0` to inspect dataset and collation failures in the main process. Check a real batch's dimensions before trying a full training job.
- For a missing monitor, match `<split>_<metric name>` against the printed metric keys. An unknown name currently logs a warning and disables monitoring for that invocation.
- For CUDA errors, try a minimal CUDA operation to distinguish a driver or wheel problem from this project. On a supported device, `CUDA_LAUNCH_BLOCKING=1` can localize asynchronous failures. Reduce batch size for memory diagnostics and record the change before comparing metrics.
- For a resume problem, check the run directory, the original `config.yaml`, the checkpoint filename, and any warnings about model, optimizer, or scheduler configuration changes. Use a distinct new run name for weight-only initialization.
