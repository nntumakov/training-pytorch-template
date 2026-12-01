# Design

## Context

`BaseTrainer` currently types its writer as a union of the W&B and Comet ML implementations. The example model and loss use the same PyTorch module conventions but have no explicit template base classes. `MetricTracker` exposes a pandas index and carries an unused writer reference.

## Decisions

### Assign one owner to each interface

| Contract | Owner | Consumers |
| --- | --- | --- |
| `BaseWriter` | An experiment tracking backend writes metrics and artifacts for a run. | The trainer reports data through the acquired writer. `TrainExperiment` acquires and closes it. |
| `BaseModel` and `BaseLoss` | Task modules define their forward signatures and named tensor outputs. | The trainer calls both through PyTorch. Inference uses the model alone. |
| `BaseMetricTracker` | A tracker holds aggregation state and exposes scalar snapshots. | The trainer and inferencer update and read the tracker. The trainer forwards snapshots to the writer. |

Put each base class in an `abstract.py` under its component package and re-export it from that package. Keep the public imports of the concrete classes as the Hydra boundary. The generic `BaseExperiment.run()` continues to own only the fit-and-evaluate sequence. Its model type can be any Python type appropriate to the experiment.

### Keep the writer boundary small

Expose `BaseWriter` in `src.logger`. The ABC has four abstract operations and one bulk convenience method.

```python
class BaseWriter(ABC):
    @abstractmethod
    def set_step(self, step: int, mode: str = "train") -> None: ...
    @abstractmethod
    def add_scalar(self, scalar_name: str, scalar: float) -> None: ...
    @abstractmethod
    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None: ...
    @abstractmethod
    def close(self) -> None: ...

    def add_scalars(self, scalars: Mapping[str, float]) -> None:
        for name, value in scalars.items():
            self.add_scalar(name, value)
```

Keep existing keyword names so backend implementations remain substitutable. `step` and `mode` apply to subsequent writes. The experiment supplies the published local checkpoint path and the base directory used for backend-relative paths, currently the parent of the run directory. Backends retain their native bulk implementation, phase-based namespacing, and media methods. Backend-specific batch hooks can use those methods when they know which backend they have.

Make `WandBWriter` and `CometMLWriter` inherit the base and annotate training consumers against it. Keep `logging.Logger` for process diagnostics. The base has no prescribed constructor. A Hydra writer target or factory accepts the existing positional logger and project-config arguments and its configured keyword arguments. The training recipe still supplies `run_name`, `id_length`, `loss_names`, and `log_checkpoints` in the writer section. Preserve those keys, both backend targets, and compatible writer objects provided through existing recipes. Constructor metadata stays at the composition boundary.

Publish checkpoints locally before calling the writer. With `log_checkpoints=false`, local checkpoints still exist and the upload hook is skipped. Once acquired, the writer closes exactly once on normal return, runtime construction failure, training failure, or interruption. If close also fails, retain the original failure and log the cleanup error. On success, surface a close failure. The fit phase owns the writer. Final evaluation runs after the fit writer has closed. Disabled W&B performs no SDK initialization and leaves the caller's active run intact.

### Describe the model and loss boundaries in PyTorch terms

Expose `BaseModel` in `src.model` and `BaseLoss` in `src.loss`. Each derives from `nn.Module` and defines an abstract `forward(*args: Any, **kwargs: Any) -> dict[str, Tensor]`. Concrete modules own their input names and signatures. Migrate `BaselineModel` and `ExampleLoss` through inheritance, retaining their constructors, Hydra targets, and parameter names. Existing weights must load with `strict=True`. Standard `nn.Module.__call__` still handles forward hooks and ordinary PyTorch behavior.

```python
class BaseModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Tensor]: ...


class BaseLoss(nn.Module, ABC):
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Tensor]: ...
```

The trainer passes the batch as keyword arguments, merges model outputs into it, then passes the updated batch to the loss. Components can accept extra kwargs for fields they do not use. Use distinct output names to avoid overwriting inputs. During training, `loss` is the differentiable scalar used by backward. Named outputs in `writer.loss_names` are available for reporting. The validation path runs with gradients disabled.

Training still accepts compatible plain `nn.Module` models and criteria. The configurable interfaces use task-defined fields, while the bundled collator and prediction exporter keep their existing classification conventions. Test custom batch fields directly through the trainer with a prepared batch. For a Hydra integration fixture use the bundled collator's `data_object` and `labels`. The bundled exporter uses `logits` and `labels` only when saving classification predictions.

### Encapsulate metric aggregation

Expose `BaseMetricTracker` and the default `MetricTracker` from `src.metrics.tracker`. Custom trackers implement five primitives and inherit snapshot construction.

```python
class BaseMetricTracker(ABC):
    @abstractmethod
    def reset(self) -> None: ...
    @abstractmethod
    def update(self, key: str, value: MetricValue, n: int = 1) -> None: ...
    @abstractmethod
    def update_batch(self, batch: Mapping[str, Tensor]) -> None: ...
    @abstractmethod
    def avg(self, key: str) -> float: ...
    @abstractmethod
    def keys(self) -> Sequence[str]: ...

    def result(self) -> dict[str, float]:
        return {key: self.avg(key) for key in self.keys()}
```

Return scalar slots first, then configured metric names, each in registration order. The default tracker returns a tuple of names, Python floats, and independent dictionary snapshots. Repeated reads keep accumulated state. Reject duplicate registration before resetting metric instances, unknown keys with `KeyError`, and invalid weights or tensor shapes with `ValueError` before changing the accumulator. Weights are positive integers. Boolean flags are invalid. The scalar update path accepts scalar slots and ordinary metric names. A stateful metric name can be observed only through batch updates, so a scalar update for it raises `ValueError`.

| Input | Reduction |
| --- | --- |
| Registered scalar | A float or single-element tensor. Weight by positive integer `n`. Values 1 with weight 2 and 3 with weight 1 yield 5/3. |
| Ordinary batch metric | Observe one scalar per batch. Outputs 1 and 3 yield 2 even when the batches contain different numbers of samples. |
| Stateful partition metric | Call `update` once per batch, `compute` on read after the first update, and `reset` for a new partition. The metric's callable batch path is unused. |

Store scalar totals and counts in the default tracker and derive means on read. Keep `0.0` for registered values before any update, and preserve an empty result for a tracker with no registrations. Preserve NaN and infinity for downstream checks. An untouched value supplies no validation evidence. The training loop still rejects a validation split that produces no batches. The tracker owns the state of its configured metrics, so give independent phases fresh stateful instances.

Type tracker attributes and method boundaries in trainer and inferencer against `BaseMetricTracker`. Keep construction of the default implementation at the current composition points. Demonstrate substitution with a small tracker implementation at the batch boundary. A completed validation partition produces one snapshot used for both logging and returned metrics, so a stateful metric is computed once for that result. Keep the old tracker `writer=` argument and attribute for compatibility, with reporting handled by the caller and new internal constructors omitting that argument.

### Check Python documentation style

Apply the rule to `src/`, root Python entry points, and `tests/`. Remove inline and standalone explanatory comments as well as commented-out code. Preserve useful contracts and rationale in docstrings or dedicated documentation. Retain shebangs, encoding declarations, and active machine directives when needed. Configuration comments follow their existing conventions.

Use one checker based on Python's tokenizer for the unittest policy test and a local pre-commit hook. Check newly added files as well as existing ones. Report a path and line for ordinary comments or decoding and tokenization errors. Ignore hashes in string literals and docstrings. Allow a shebang on the first line, an encoding declaration in a location recognized by Python, and a narrow list of recognized formatter or diagnostic directives. Require specific rule codes where the tool supports them. A lookalike prefix or an ordinary explanation beside a directive does not qualify. Test accepted and rejected examples and document the allowlist in the development guide.

### Give the tests an explicit structure

Verify each component as it lands, then finish the suite migration and run end-to-end gates after the code changes. Use importable `tests/unit/` and `tests/integration/` directories for Python 3.10 discovery. Inventory existing named cases before moving them. Retain each regression scenario through a named test or an equivalent assertion in a focused replacement.

| Test layer | Required behavior |
| --- | --- |
| Data and configuration | Compose the bundled Hydra recipes, verify targets resolve, check CPU device configuration, cover dataset/split construction, cache-hit and cache-miss RNG, and collate order, shapes and dtypes. |
| Batch preparation | Verify device movement and phase-specific transforms, and ensure evaluation keeps short final batches even on a split named `train`. |
| Components | Cover writer delegation and close behavior, model and loss invocation and gradients, all three tracker reductions, and reset and snapshot semantics. |
| Persistence | Verify strict model-state round trips, bare and wrapped checkpoint loads on CPU, atomic writes, and resume with a previous best checkpoint. |
| Python workflows | Cover a custom ensemble, ordinary modules through the actual recipe path, repeated notebook-style runs, split validation, and stochastic evaluation parity for in-memory and checkpoint weights. |
| CLI workflows | Run `train.py` then `inference.py` on the produced checkpoint, compare weights and metrics with Python for the same settings, and check predictions and sample order. Run `tune.py` with the tuning extra and compare its selection and final metrics with Python. Verify journal failure handling and validation-only selection. |

Use CPU fixtures, fixed seeds, temporary dataset and output roots, and mocked tracking SDK calls. CLI tests launch scripts with the current Python executable, a timeout, and captured diagnostics. Isolate data caches, Hydra output, and run artifacts from the working checkout. When a path derives from the repository root, use an isolated fixture checkout or an explicit test path override.

Verify both dependency profiles. With `dev`, ordinary train and inference integration runs pass and tuning-dependent cases skip explicitly. With `dev,tuning`, the full suite includes the tuning scenarios. Document `python -m unittest discover -s tests` and the per-layer commands. The acceptance gate is the behavior matrix, with no numerical coverage target.

```bash
uv sync --locked --extra dev
uv run --no-sync python -m unittest discover -s tests -v

uv sync --locked --extra dev --extra tuning
uv run --no-sync python -m unittest discover -s tests/unit -v
uv run --no-sync python -m unittest discover -s tests/integration -v
uv run --no-sync python -m unittest discover -s tests -v
```

## Risks / Trade-offs

A base class can accidentally narrow accepted recipes. Verify a compatible plain PyTorch module and a minimal custom writer through the runtime. Compare baseline checkpoint keys and evaluation outputs to catch migrations that alter the wire format.
