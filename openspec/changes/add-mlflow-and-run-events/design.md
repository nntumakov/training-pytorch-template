# Design

## Context

The writer abstraction already supports fan-out for metrics and artifacts. Python logging is a separate concern. The CLI currently also exposes final metrics as machine-readable stdout lines.

## Decisions

- Configure per-workflow Python loggers with a stderr handler and optional run file. Emit stage events through a shared helper and forward them to an active writer. Keep the scalar result output on stdout.
- Implement MLflow with the client API and explicit run IDs. Bind to the output directory to persist the training run association. Use SQLite by default and honor an explicit tracking URI or the environment. Defer SDK import to writer construction.
- Use separate presets for MLflow and local experiment output. Configure both destinations explicitly when composing writers.
- Preserve the fit writer lifecycle. Final evaluation can use its workflow diagnostics, and standalone evaluation can acquire an optional writer. Optuna publishes trial events through its study writer.

## Verification

Exercise a real local MLflow database, composed logging, CLI streams, checkpoint resume, and the dependency profiles on CPU.
