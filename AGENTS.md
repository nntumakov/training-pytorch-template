# Working in this repository

This is a single-device PyTorch research template with a synthetic classification example. Preserve the current layout under `configs/` and `src/`. The example is a reference for adapting the template to another task.

- Read [Usage](docs/usage.md) for setup, a CPU smoke run, inference, and resume. Read [Architecture](docs/architecture.md) before changing the data, metric, or checkpoint contract.
- Use [Development](docs/development.md) to find change points and their verification steps. Use [Experiments](docs/experiments.md) to compare settings, seeds, and evaluation results.
- Start at `train.py` or `inference.py` and the relevant Hydra config. Follow changes to the batch through the dataset, collate function, model, loss, and metrics. The example keys are `data_object`, `labels`, `logits`, and `loss`.
- Use validation for checkpoint selection. Test evaluation belongs to the standalone inference entry point in the baseline. Report non-additive metrics over a full partition using the `PartitionMetric` lifecycle.
- Resume starts after a completed checkpoint. Preserve the original run snapshot and checkpoint compatibility when changing persistence.
- Run CPU checks from the repository root. Use disabled W&B logging and a unique run name for smoke runs. Keep generated datasets, predictions, logs, and checkpoints out of version control.

Run the [local acceptance checks](docs/development.md#verification) in the locked `dev` environment. Include the `tuning` extra for changes to Optuna or end-to-end verification. Run the [Git hook](docs/development.md#git-hooks) with the development environment on `PATH`.

OpenSpec is configured for Codex. When working on an OpenSpec change, read `openspec/config.yaml` and the relevant baseline specs before modifying behavior. Use the checked-in skills in `.agents/skills/` for the requested workflow. If `openspec` is absent from PATH, run the same subcommand with `npx --yes @fission-ai/openspec@2.1.1`. See [OpenSpec workflow](docs/openspec.md) for proposal, apply, and archive. Direct bug fixes and documentation edits can follow the user's requested workflow.
