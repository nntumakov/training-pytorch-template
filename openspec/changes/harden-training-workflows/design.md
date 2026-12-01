# Design

## Decisions

- Acquire a per-run filesystem lock across the full training session. Keep fresh directory creation exclusive. Treat the original config and Git snapshot as evidence of an existing template run. Validate paths before replacement or resume.
- Keep the checkpoint config field for older readers. Store resolved compatibility fields separately for new resume decisions. Reconcile the best-model alias atomically with the selected checkpoint after fitting.
- Share TrainExperiment's resource scope between the complete experiment and a typed fit result. Optuna consumes the fit result and retains the BaseExperiment fit and evaluate contract. Trainer and inferencer factory overrides live in their respective Hydra sections and can also be supplied through Python.
- Bound recoverable OOM to forward, backward and gradient preparation. Clear partial gradients after unwinding the failed batch. Propagate optimizer, scheduler and metric failures. Batch skipping can leave forward-side effects such as updated training buffers and consumed RNG state.
- Use per-split locking and an atomically published synthetic index. Build the metric step from the cumulative batches of the evaluated invocation. Reconcile surplus numbered prediction artifacts only after the partition succeeds.
- Isolate inference association filenames and validate training association ownership when a template run ID is available. Preserve W&B terminal status and reuse Comet capture options across creation and resume.

## Compatibility

Existing training checkpoints and original run snapshots remain readable. Standalone inference writes its association separately so downstream tools can distinguish the owner. The default CLI and Python implementations share the same workflows.
