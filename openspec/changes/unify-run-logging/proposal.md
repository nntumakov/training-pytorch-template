# Proposal

## Why

Workflow milestones currently take separate paths to Python logging and experiment writers. Ordinary diagnostics take only the first path, and final evaluation runs after the writer closes. Hydra also configures its own job logging. A run needs one application log stream with explicit destinations and a generic CLI for configured experiments.

## What Changes

- Publish application diagnostics with standard Python logging and route the same records to the terminal, the run log, and the selected writer destinations.
- Record the main execution stages and their outcomes for training, evaluation, and tuning. Preserve error propagation, checkpoint selection, metric names, and machine-readable CLI output.
- Support explicit Local and MLflow composition, with a single warning for each writer that lacks text log support.
- Add a Hydra entry point for configured experiments while preserving the training, inference, and tuning commands.

## Capabilities

### New Capabilities

- `run-logging`: application logging, destination isolation, stage coverage, and Hydra ownership.

### Modified Capabilities

- `experiment-execution`: generic CLI for a configured experiment.

## Impact

The change affects run diagnostics, writer lifecycle, built-in workflows, Hydra recipes, documentation, and CPU verification. It uses the existing logging and tracking dependencies.
