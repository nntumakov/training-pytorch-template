# Tasks

## 1. Enforce Python comment policy

- [x] 1.1 Scan all first-party Python and stubs and document the source scope and directive allowlist. Keep useful explanations in docstrings or contributor documentation and correct misleading configuration comments. Verify zero explanatory Python comment tokens in the complete working-tree scan.
- [x] 1.2 Implement per-file encoding and tokenization diagnostics with physical line numbers. Test invalid UTF-8 after 5,000 lines, invalid and non-text codecs, UTF-16 without BOM, CRLF, valid encoded sources, hash literals, and first-line explanations that resemble headers. Verify that the command checks later files and that the same fixtures behave correctly in pre-commit, including a file named `token.py`.

## 2. Finish model, loss, tracker, and experiment contracts

- [x] 2.1 Synchronize model and criterion phase changes. Verify train → validation → train, disabled gradients in validation, and unchanged validation-time running statistics. Keep forward hooks, gradients, strict model state loading, and plain module compatibility covered.
- [x] 2.2 Implement and document the optional named loss-weight field and the default label-count and unit-weight rules. Test all configured mean losses on batches with weights 2 and 1 and means 1 and 3. Assert both the 5/3 aggregate and the validation monitor input through the actual training workflow.
- [x] 2.3 Save compatible criterion state in numbered and best checkpoints. Verify pre-update state on resume, behavior for a changed loss recipe, and legacy resume with the old checkpoint shape. Document model-only optimizer ownership and standalone weight loading.
- [x] 2.4 Allow independent tracker instances at trainer and inferencer construction. Verify calls during a full training epoch and two validation or inference partitions, state reset, and one validation snapshot shared by logging and return. Keep scalar, batch, and partition reductions in focused unit tests.
- [x] 2.5 Keep one accurate logging hook contract and update the metric lifecycle example and contributor change points. Verify a runnable extension example changes a reported partition scalar, receives the actual validation partition name, and uses the documented model and loss batch keys.
- [x] 2.6 Extend the generic experiment test to assert fit/evaluate order and exact fitted-object identity and to prove a fit exception propagates without an evaluation call. Verify the non-PyTorch ensemble still executes in memory.

## 3. Finish writer lifecycle and local publication

- [x] 3.1 Resolve the writer metadata at Hydra composition and verify a custom writer receives the numeric scheduler step size and can mutate its private snapshot without changing runtime state or the input recipe. Assert the fit writer has closed before final evaluation.
- [x] 3.2 Roll back SDK handles on adapter setup failures and fail clearly when a configured Comet SDK is unavailable. Verify Comet online and offline new and resume paths, no interactive login for offline, rollback after failure of either metadata call, and original error precedence if ending the run also fails. Retain W&B disabled and phase/scalar forwarding tests.
- [x] 3.3 Publish all due checkpoint files before invoking the writer. Inject an artifact failure when a numbered and best checkpoint are both due and verify both local checkpoints can be loaded, one close occurs, and the original error propagates.

## 4. Separate test layers and verify training artifacts

- [x] 4.1 Move subprocess workflows into importable `tests/e2e/`. Organize the remaining suites by component or workflow, preserve existing regression cases, and document full and per-layer unittest discovery. Verify the four discovery commands and maintain isolated fixture data, Git, Hydra and artifact roots.
- [x] 4.2 Extend CPU end-to-end training with the default concatenated dataset and transforms. Use a loader-length epoch, batch size 10 and explicit scheduler step size to assert three optimizer steps, full 15-example validation, and no held-out data before standalone inference. Keep one-batch CLI/Python parity.
- [x] 4.3 Verify resume with independent current-LR, Adam step and StepLR phase expectations. Change optimizer or scheduler settings in a separate run and prove both states start fresh while weights restore. Interrupt a real training loop between completed epochs and resume from the readable previous checkpoint.
- [x] 4.4 Make the fixture Git commit and tracked changes distinguish the original invocation from resume. Assert saved revision and patch contents for both, original config and Git bytes, the shared run ID, and the resumed epoch. Exercise both bare and wrapped weight-only initialization through `TrainExperiment` with real fresh optimizer and scheduler state.

## 5. Verify inference and tuning independently

- [x] 5.1 Use two uneven partitions with known logits and labels. Assert each indexed CPU prediction and label, exact filenames per split, expected macro accuracy per partition, and reset between them. Keep the actual CLI/Python parity case and metrics-only evaluation.
- [x] 5.2 Expand Optuna preflight tests for invalid budget, direction, validation and final split selections, metric name, forbidden paths, and malformed distributions. Verify no training invocation, candidate output, or held-out dataset access on rejection.
- [x] 5.3 Inspect every successful trial's persisted config and checkpoint. Verify parameters match the journal, checkpoint monitor and score match the objective, every candidate starts with fresh state, directories are distinct, and ranking independently yields the stored winner. Keep finite-score, interruption, and hold-out regressions.
- [x] 5.4 Add a real tuning CLI failure case using empty validation. Assert nonzero exit, readable failed records and null winner, no final evaluation or held-out cache, and diagnostics that distinguish failure from timeout.

## 6. Run acceptance gates

- [x] 6.1 Record the requirement-to-test mapping and actual test and skip counts. Run unit, integration, end-to-end, and full discovery on CPU with the locked `dev,tuning` profile. Verify Python 3.10–3.12 and run locked `dev` discovery with skips limited to Optuna-dependent cases.
- [x] 6.2 Run Ruff lint and formatting checks, ty, the shared checker, pre-commit with newly added paths included, and strict OpenSpec validation. Compare the published example commands and complete artifact inventory to the acceptance scenarios.
