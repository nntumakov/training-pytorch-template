## ADDED Requirements

### Requirement: Portable training and inference

Python callers SHALL be able to use the training and inference loops with PyTorch, tqdm, their dependencies and the standard library. The portable and configured workflows SHALL share checkpoint selection and completed-epoch resume logic.

#### Scenario: Train and resume without research adapters
- **WHEN** a caller supplies a mapping and constructed modules, loaders, metrics and writer
- **THEN** the runner SHALL fit, select validation weights and resume from a completed checkpoint without importing Hydra, TorchMetrics, media libraries or tracking SDKs
- **AND** standalone inference SHALL accept a source-only batch

### Requirement: Task-specific batches

The configured loader SHALL accept a custom collator and retain the example default. A trainer subclass SHALL be able to extend the forward step while retaining the standard optimization and reduction behavior.

#### Scenario: Variable length batches
- **WHEN** a task pads variable lengths and supplies a count of valid elements
- **THEN** the trainer SHALL use the configured count for loss reporting
- **AND** the forward hook SHALL be able to supply validation predictions to a partition metric
