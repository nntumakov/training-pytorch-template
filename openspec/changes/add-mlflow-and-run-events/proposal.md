# Proposal

## Why

Training has its own diagnostic logger while evaluation and tuning rely on progress bars and ad hoc prints. A shared event stream makes the main execution stages visible from the CLI and preserves them with each run. MLflow provides another destination for metrics and artifacts.

## What Changes

- Add an optional MLflow adapter and a standalone Hydra recipe. Allow explicit fan-out through the existing writer composition.
- Emit structured stage events through Python logging and configured writer destinations.
- Keep CLI metric output stable and preserve caller logging configuration.

## Capabilities

### Modified Capabilities

- `component-contracts` gains an MLflow writer and a shared stage event contract.

## Impact

The change covers the logger package, training and evaluation workflows, Optuna, Hydra recipes, and CPU verification. MLflow installs through its own dependency extra.
