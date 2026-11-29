# Verification

- The real SQLite tracking test verifies the standalone Hydra preset, phase-qualified metrics, figures, audio, checkpoints, structured events, caller run isolation, and FINISHED, FAILED, and KILLED states.
- The CLI tests verify MLflow run reuse on resume, an independently tracked inference run, and console stage events on stderr while metrics remain on stdout.
- CPU discovery passed 71 tests with the full extras on Python 3.10, 3.11, and 3.12. The dev profile passed 62 tests and skipped nine optional SDK tests. The dev and mlflow profile also ran the three MLflow tests with Optuna absent.
- Ruff lint and format, ty, the comment checker, pre-commit, lockfile validation, and strict OpenSpec validation passed.
