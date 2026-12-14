## Why

Importing the training loops currently loads the Hydra data builder, example metrics and media adapters. Tasks that only need PyTorch end up copying the loops and maintaining a second checkpoint policy.

## What Changes

- Expose the same epoch runner to Python callers with ordinary mappings and prebuilt components.
- Keep configuration, tracking backends and plotting optional at the core import boundary.
- Let tasks customize collation and the forward step without duplicating optimizer logic.

## Capabilities

### New Capabilities

### Modified Capabilities

- `component-contracts` — portable execution and task-specific batch construction.

## Impact

The trainer package, loader builder, logger exports and experiment adapter change. The existing Hydra commands, installed defaults and checkpoint format remain supported.
