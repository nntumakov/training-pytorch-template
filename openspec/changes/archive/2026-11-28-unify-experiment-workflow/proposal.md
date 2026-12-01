# Proposal

## Why

Experiments should express how to obtain a fitted model and how to evaluate it. Epoch-based training, hyperparameter search, and multi-stage fitting can share that boundary while choosing their own procedure.

## What Changes

- Define a common fit-and-evaluate lifecycle with a result containing the fitted model and its evaluation metrics.
- Provide `TrainExperiment` and `OptunaExperiment` as concrete workflows. Reuse the trainer for numerical work and the inferencer for evaluation.
- Make the same workflows available in notebooks and through CLI adapters. Preserve completed-epoch resume and standalone checkpoint inference.

## Capabilities

### New Capabilities

- `hyperparameter-tuning` — Bounded search, validation-based selection, trial history, and evaluation of the resulting model.

### Modified Capabilities

- `experiment-execution` — Extensible fit-and-evaluate contract and a standard training experiment.
- `partition-evaluation` — Reusable evaluation of a fitted model and standalone evaluation of explicit checkpoints.

## Impact

Affects experiment composition, trainer and inferencer boundaries, and Hydra CLI adapters. The built-in tuning workflow adds an optional Optuna dependency.
