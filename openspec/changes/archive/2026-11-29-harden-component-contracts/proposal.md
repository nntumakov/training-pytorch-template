# Proposal

## Why

The template mixes concrete backends with runtime interfaces, and much of its test coverage lives in two broad experiment modules. Small component contracts and a test layout organized by behavior will make extension points easier to discover and verify.

## What Changes

- Keep explanations of Python code in docstrings. Remove inline explanations, standalone implementation comments, and commented-out code.
- Introduce base classes for experiment writers, models, losses, and metric trackers. Migrate the existing implementations and use the abstractions at their runtime boundaries.
- Organize the test suite by component and workflow. Keep the current regressions and cover the new contracts, including CPU CLI and Python integration.

## Capabilities

### New Capabilities

- `component-contracts` — Extension points for experiment logging, model/loss modules, and metric aggregation, with source-style and automated workflow checks.

### Modified Capabilities

Existing experiment, tuning, and evaluation requirements continue to apply.

## Impact

Touches Python sources, the unittest suite, and contributor documentation. Existing Hydra targets, batch payloads, and checkpoint formats remain compatible. The standard suite needs no new test framework or remote services.
