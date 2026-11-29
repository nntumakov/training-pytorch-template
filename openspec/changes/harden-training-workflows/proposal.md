# Proposal

## Why

The review reproduced unsafe output replacement, divergent model selection after rewinding a checkpoint, and training metrics routed to an inference run. Smaller gaps in task extension, tuning, dataset publication and backend adapters make the template harder to reuse with real experiments.

## What Changes

- Protect training output ownership and make selected weights and checkpoint compatibility consistent after resume.
- Expose trainer and inferencer factories through the standard recipes. Reuse the built-in fitting workflow in tuning and evaluate the study winner once.
- Bound recovery from batch OOM, validate inference inputs and keep exports and metrics consistent across partitions.
- Give standalone inference and training separate MLflow associations. Preserve run outcome in W&B and configured capture options in Comet.

## Capabilities

### Modified Capabilities

- `experiment-execution` — output ownership, checkpoint integrity, OOM and synthetic cache concurrency.
- `component-contracts` — task factory composition and tracking adapter consistency.
- `partition-evaluation` — empty inference, partition metrics and repeated exports.
- `hyperparameter-tuning` — fit-only candidates and a single final evaluation.

## Impact

The change covers the standard training, tuning and inference workflows, their Hydra and Python interfaces, and the CPU regression suite.
