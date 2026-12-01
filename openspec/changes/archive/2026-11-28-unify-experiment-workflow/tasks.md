# Tasks

## 1. Define the experiment boundary

- [x] 1.1 Implement the fit-and-evaluate lifecycle and typed result. Verify that a custom Python experiment can combine multiple fitted models and evaluate the exact returned ensemble without a checkpoint or Hydra config.
- [x] 1.2 Document the Python extension point and verify the documented custom experiment with a small fixture.

## 2. Integrate training and evaluation

- [x] 2.1 Implement `TrainExperiment` using the training runtime and existing checkpoint format. Verify best versus last weights, monitoring disabled, early stopping, and completed-epoch resume.
- [x] 2.2 Reuse inference for fitted-model evaluation and preserve the standalone checkpoint entry point. Verify split selection, metrics-only evaluation, and short final batch export.
- [x] 2.3 Route the existing CLIs through their adapters. Compare CLI and Python results for the same CPU recipe and verify repeated notebook-style invocations.

## 3. Integrate Optuna

- [x] 3.1 Implement the bounded built-in search and trial history. Verify fresh candidate state, validation-only ranking, failed and non-finite candidates, and readable history after interruption.
- [x] 3.2 Verify final metrics are computed on the returned winner and held-out data is used only in final evaluation. Document and exercise CLI and notebook usage.
