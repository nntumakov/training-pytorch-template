# Verification

## Regression coverage

| Review finding | Verification |
| --- | --- |
| Run ownership and resume containment | Checkpoint tests cover escaping names, replacement of recognized runs, untouched unrelated folders, external and symlinked checkpoints, and original snapshot bytes. The component wiring suite checks a competing invocation while the directory is held. |
| Selection and checkpoint compatibility | The rewind test compares the chosen numbered checkpoint and model_best.pth byte-for-byte. Workflow tests exercise a changed environment-backed LR and a copied checkpoint owned by a different run. Legacy checkpoint tests still cover missing compatibility and criterion fields. |
| Fit and evaluation boundaries | Optuna is exercised with a criterion-dependent validation metric and an independent final evaluator. The CLI test configures both task-loop targets and verifies the selected checkpoint and reported inference result. |
| OOM and cache publication | A CPU-injected OOM before optimization skips that batch, while a metric OOM fails the run. The shared-cache test overlaps cold readers and checks one generator and matching records. |
| Inference and export | A shorter second partition gets a larger writer step. A shorter repeated export preserves unrelated and unselected files. Empty inference is rejected and a meta-device probe checks prediction and label transfers. |
| Tracking backends | Real SQLite tests share the output directory between inference and training, verify the original resume ID, and reject a foreign tracking tag. Adapter tests verify W&B exit status and Comet capture settings on fresh and resumed runs. |

## Acceptance results

- The locked `dev,tuning,mlflow` profile passed all 96 tests on Python 3.10, 3.11 and 3.12.
- The locked `dev` profile passed 81 applicable tests and skipped 15 optional-SDK tests on Python 3.12.
- The CPU smoke through `main.py` and standalone inference produced a completed checkpoint, Hydra snapshots, structured logs and 15 predictions per validation and test partition.
- The locked W&B offline SDK retained both scores for uneven partition sizes and recorded exit code 1 for a failed session. MLflow was verified against SQLite and Comet constructor flags were verified with SDK doubles.
- Ruff lint and format, ty, lockfile validation, Python comment style, pre-commit and strict OpenSpec validation passed.
- Device checks used CPU, simulated CUDA OOM exceptions and a meta-device metric probe.
