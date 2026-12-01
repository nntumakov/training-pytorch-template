# Tasks

## 1. Standardize the writer

- [x] 1.1 Add and export `BaseWriter`, migrate W&B and Comet ML, and type training consumers against the base. Mock the SDKs to verify step and phase namespacing, scalar and checkpoint forwarding, close, and disabled W&B without initialization.
- [x] 1.2 Run Hydra and `TrainExperiment` with a minimal custom writer. Assert that enabled uploads see published files, disabled uploads preserve local checkpoints, and close runs once after acquisition. Cover setup failure, interruption, unsuccessful cleanup after a successful fit, and a training error followed by a cleanup failure.

## 2. Introduce model and loss bases

- [x] 2.1 Add and export `BaseModel` and `BaseLoss`, then migrate the baseline classes. Run a model and loss with custom fields through a prepared trainer batch. Assert forward hooks, named scalar loss outputs, gradient flow, and a strict state-dict round trip.
- [x] 2.2 Document the extension contracts and bundled collate and export conventions. Verify that Hydra resolves the existing targets and accepts a plain compatible model and loss. Compare old baseline parameter keys and restore their weights with `strict=True`.

## 3. Normalize the tracker

- [x] 3.1 Add and export `BaseMetricTracker`, use its default snapshot implementation in the concrete tracker, and type training and inference boundaries against the base. Exercise a minimal alternate tracker through the batch boundary and verify that validation shares one snapshot between the writer and its result.
- [x] 3.2 Assert ordered names, detached snapshots, duplicate and unknown name handling, invalid weights and tensor shapes without state changes, weighted scalars, equal-per-batch means, and partition-wide metrics. Reject scalar updates to stateful metric names. Verify reset and repeated reads across uneven partitions while preserving the empty-validation regression.

## 4. Harden Python style

- [x] 4.1 Remove internal Python comments and dead commented code. Move useful content to docstrings or contributor documentation. Run the tokenizer check across all in-scope files and verify Ruff and ty.
- [x] 4.2 Document the scope and allowed directives. Exercise the shared tokenizer check from unittest and pre-commit on ordinary comments, valid directives, lookalikes, docstrings, and decoding or tokenization errors.

## 5. Consolidate and extend coverage

- [x] 5.1 Inventory and preserve the existing named regression cases. Organize focused tests under `tests/unit/` and `tests/integration/`, complete the coverage matrix in the design, and verify discovery using the documented full and per-layer commands.
- [x] 5.2 Automate CPU CLI and Python parity for training, resume, inference, and tuning. Compare checkpoint weights, metrics, prediction artifacts, and study history. Assert that subprocesses use temporary data and output roots, enforce a timeout, and retain diagnostics on failure.
- [x] 5.3 Verify the `dev` profile and the `dev,tuning` profile, including tuning skips only in the former. Run the full gates with Ruff, ty, pre-commit, unittest discovery, and strict OpenSpec validation.
