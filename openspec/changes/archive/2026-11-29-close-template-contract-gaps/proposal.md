# Proposal

## Why

The current suite passes on CPU and the Python sources contain no comment tokens. Review reproduced incorrect validation behavior for custom losses, a Comet acquisition leak, and comment checker failures. The successful CLI tests compare shared implementations and leave several behavioral invariants without independent assertions.

## What Changes

- Synchronize model and criterion modes in the training recipe and give tasks an explicit way to weight reported batch losses. Exercise model, loss, writer, and tracker extension points through the runtime.
- Give writer adapters clear acquisition and cleanup behavior. Correct the runnable references and the documentation for the writer configuration payload, partition metrics, and the batch logging hook.
- Make the Python comment checker reject lookalike headers and continue through malformed files with accurate diagnostics. Keep legitimate source headers and machine directives.
- Establish separate unit, integration, and subprocess end-to-end test layers. Preserve the current parity checks and add independent assertions for the default recipe, checkpoint and resume state, prediction export, and candidate selection.
- Keep the experiment boundary generic. Verify that the same fitted object is evaluated and returned and that a fit failure prevents final evaluation.

## Capabilities

### Modified Capabilities

- `component-contracts` adds requirements for component substitution, writer acquisition, reference examples, Python comment diagnostics, and verification layers. Its baseline is the completed `harden-component-contracts` delta.
- `experiment-execution` adds stateful criterion resume and concrete verification of baseline training and stored optimizer, scheduler, and Git state.
- `partition-evaluation` adds independent prediction and partition-metric checks.
- `hyperparameter-tuning` adds observable preflight and per-candidate evidence requirements.

## Impact

The follow-up affects the training and inference runtime, tracking adapters, style checker, contributor examples, and test layout. Existing Hydra target paths, the classification batch and prediction file conventions, and weight loading from existing checkpoints remain supported. The tests use CPU, temporary fixture paths, and mocked SDKs for backend lifecycle verification.
