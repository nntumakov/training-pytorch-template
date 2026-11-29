# Design

## Context

In `recsys-training-lab` at `87c8d8b`, the experiment owns both model selection and evaluation. In this template the common boundary is the fitted model. Each experiment determines how to obtain it and how to evaluate it. The PyTorch training runtime can be reused inside that procedure.

## Decisions

### One fitted model crosses the boundary

```python
ModelT = TypeVar("ModelT")
Metrics = Mapping[str, float]

@dataclass(frozen=True)
class ExperimentResult(Generic[ModelT]):
    model: ModelT
    metrics: Metrics

class BaseExperiment(ABC, Generic[ModelT]):
    def run(self) -> ExperimentResult[ModelT]:
        model = self._fit()
        return ExperimentResult(model=model, metrics=self._evaluate(model))

    @abstractmethod
    def _fit(self) -> ModelT: ...

    @abstractmethod
    def _evaluate(self, model: ModelT) -> Metrics: ...
```

These are the semantic operations of the contract. The base provides sequencing and returns a typed result that keeps the exact model passed to evaluation. Extensions choose the model type, the full fitting procedure, the evaluation data and the metric names. An experiment can train multiple candidates, warm-start a second stage, run cross-validation before refitting, or return a fitted ensemble. An ensemble is one model for the final evaluator. Intermediate scores and trial histories can be exposed as details of the concrete experiment. The acceptance case for the boundary is a custom experiment that trains multiple models, combines them, and then computes metrics for that exact combined model.

Run directories, checkpoints, writers, JSON summaries, and resume belong to the concrete workflow or reusable helpers it opts into. Persisted runs can still publish metrics and artifact metadata, while the model remains a live object in the Python result. A checkpoint path is useful for persistence and later evaluation. It is unnecessary at the fit-to-evaluate boundary in the same process.

### Built-in workflows and existing runtime

| Owner | Responsibility |
| --- | --- |
| `BaseExperiment` | Sequence fitting and evaluation, then return the model and its metrics. |
| `TrainExperiment` | Fit with the existing epoch and validation machinery. Own model selection, early stopping, and checkpoint/resume policy. Return the selected model with the selected weights loaded, or the final weights when selection is disabled. Evaluate the returned weights on the configured final splits. |
| `BaseTrainer` | Execute training and validation passes and expose state for checkpoints. Own optimizer, scheduler, and task-specific batch operations. |
| `OptunaExperiment` | Use Optuna to find the model in its fit phase. Own sampling, candidate fitting, validation scoring, trial history, and the built-in selection policy. Evaluate the selected model once the search is over. |
| `Inferencer` | Evaluate a supplied model or load a checkpoint for standalone inference. Share batch preparation and weight loading with training where useful. Handle optional prediction export. |

The built-in Optuna workflow starts with a training recipe and a validation objective. It builds fresh candidates, scores their fitted models on validation, and retains or restores the winning weights. Expect the trial score and final evaluation metrics to be separate, even if both include the same metric name. The standard study evaluates the winner on the configured final splits and keeps the held-out test split outside candidate selection. A custom experiment can use Optuna's native API inside `_fit()` to define its own workflow, including a search followed by refitting. The base contract defines neither a trial input nor a trial result. The built-in study remains a bounded, serial recipe, with an optional Optuna dependency.

Evaluation of existing weights stays available directly through `Inferencer`. It is also a reusable evaluator inside a fit-and-evaluate experiment.

### Same experiment from a notebook and the terminal

```python
trained = TrainExperiment(...).run()
tuned = OptunaExperiment(...).run()
print(tuned.metrics)
model = tuned.model
```

A custom experiment uses the same `run()` directly in Python. CLI adapters compose Hydra settings, construct the chosen workflow, and call it. Existing `train.py` and `inference.py` retain their config conventions, with `tune.py` for the built-in search. Notebook workflows can use Python objects or the same config adapters. Repeated notebook runs with the same recipe get fresh runtime state by default.

## Risks / Trade-offs

- Weights can change between model selection and evaluation. Compare the exact returned model with the selected checkpoint in a regression test where best and last epochs differ.
- A final evaluation can be expensive. Configure the final splits in the concrete workflow and keep held-out evaluation outside the selection loop.
- An in-memory returned model can retain device memory. Let the caller own the model lifetime, and keep candidate cleanup inside the search.

## Migration Plan

1. Introduce the small fit-and-evaluate contract and verify it with a custom multi-model experiment.
2. Implement the built-in training workflow on the existing runtime, including checkpoint compatibility. Reuse standalone inference for final evaluation where convenient.
3. Add the built-in Optuna workflow and CLI adapter. Verify the separation of selection and final metrics.
