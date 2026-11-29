# Design

## Context

The review used the current worktree, three independent reviews, Python tokenization, temporary checker inputs, and CPU unittest discovery. The tuned profile passed 39 tests. The inventory contains 22 unit tests and 17 tests discovered under integration. Two of the integration tests launch public CLI subprocesses. Six tests depend on Optuna. A Python token scan found zero comment tokens across the 61 first-party files discovered by the current policy. YAML inline configuration comments are present and are allowed by the existing change.

| Area | Evidence from the current worktree | Remaining work |
| --- | --- | --- |
| Python style | The clean source tree passes. A malformed byte on line 5001 was reported on line 905. A UTF-16 cookie without BOM and a base64 cookie raised exceptions outside the checker. An explanatory first-line comment containing `coding: utf-8` passed. See `tools/check_python_comments.py` lines 29–65. | Repair header matching and error isolation. Test the command and pre-commit wiring with the same malformed inputs. |
| Model and loss | `src/trainer/abstract.py` switches only the model at lines 124 and 187. A probe loss observed training mode in validation. `src/trainer/trainer.py` lines 48–51 fall back to weight 1 without `labels`. A ranking fixture with two uneven batches returned 2.0 for each reported loss when sample weighting yields 5/3. | Switch both modules, define task-owned reduction weights, persist compatible criterion state, and document model-only optimizer ownership. |
| Writer | `src/logger/cometml.py` lines 72–83 acquires a run before setting metadata. Injected `log_parameters` failure propagated with zero calls to `end()`. The offline path also calls `login()`. The writer payload at `src/experiments/training.py` line 100 delivers unresolved interpolation text despite the development guide. | Add adapter acquisition rollback and test backend mode selection. Resolve an independent project metadata snapshot at composition. |
| Tracker and examples | The tracker contract and three reductions are present. `src/trainer/abstract.py` lines 103–111 and `src/trainer/inferencer.py` line 72 construct concrete trackers unconditionally. The alternate tracker test calls a prepared batch directly. `src/metrics/example.py` lines 20–21 directs readers to the callable path while tracking uses the partition lifecycle. | Add explicit runtime substitution and verify it over real passes. Correct examples, logging hook guidance, and the guide's weight-loader location. |
| Persistence | CLI parity asserts Adam step counts and shared model weights. The unit snapshot case mocks Git capture and the CLI test initializes an empty commit. Neither independently proves StepLR position or that Git file contents describe the invocation. The checkpoint loop interleaves local publication and artifact reporting at `src/experiments/training.py` lines 269–273. | Assert scheduler state, run identity, before/after artifacts, and interruption plus resume. Publish the epoch's due files before any upload. |
| Inference and tuning | CLI parity compares serialized outputs produced by the same exporter and loads only the winner's weights. The inference fixture asserts labels and file count. Preflight exercises missing paths and inverted bounds. | Add known class and metric expectations, candidate-by-candidate persistence checks, invalid-input coverage, and a subprocess run with a failed journal. |
| Baseline coverage | CLI training uses `configs/tuning.yaml` and its one-batch overrides. The concatenated example is used for ordered inference in a Python test. | Run a short training epoch through the standard concatenated dataset and transform recipe as well as the one-batch preset. |

## Goals / Non-Goals

Keep the public Hydra names, classification batch and prediction keys, package layout under `src/` and `configs/`, and legacy checkpoint loading. Keep the generic experiment boundary as `_fit()` followed by `_evaluate(model)`, with the same object returned and evaluated. Study orchestration and checkpoint selection belong to the corresponding concrete experiments. This change targets single-device CPU verification with mocks for backend SDK boundaries.

## Decisions

### Train and persist the criterion consistently

Set model and criterion modes at the pass boundary. Exercise a criterion containing BatchNorm running buffers or another observable mode-dependent module. Keep gradient disabling in validation and verify it during the loss call. The bundled optimizer owns model parameters. A task with trainable criterion parameters can arrange its own optimization in a custom experiment or trainer.

Allow a recipe to name a scalar batch field for its loss weight. The field can originate from the dataset, transform, model, or criterion, and must contain a positive integer count. A shared denominator covers all named losses in that recipe. Document the bundled label-count weighting and the unit-weight fallback for recipes without labels or explicit weights. Teach tasks with multiple denominators to compute those reductions through their own trainer. Keep loss backpropagation based on the original differentiable scalar and use the weighting only for reported means. Check the reported value and its use in selection with a deterministic 5/3 case.

Store criterion state in an additive checkpoint field and restore it when the saved criterion recipe is compatible. The prior checkpoint format and weight-only loading still work. Keep strict state loading for matching components. Test a real buffer before the first resumed update plus a legacy checkpoint with the new field absent.

### Make component substitution visible at composition

Accept optional phase trackers as keyword arguments at the runtime construction boundary for trainer and inferencer, preserving existing call sites and default construction. Hand each phase an independent instance when appropriate and verify the real three runtime paths without overriding tracker attributes after construction. Keep the tracker base free of backend calls. The contributors' example should run model and loss through PyTorch calls, show how the tracker reduces real batches, and demonstrate where the writer or logging hook consumes results.

Build writer metadata from a resolved plain configuration snapshot. Backend adapters own rollback between acquisition and returning the fully initialized writer. The experiment owns closing after the writer has been returned. Check all Comet constructor paths with mock SDKs, including offline new and resume, metadata failure, cleanup failure, and SDK import handling. Preserve the original exception when both setup and rollback fail. Evaluate the selected model after the fit writer closes. Keep the custom writer fixture at the real Hydra target and assert that it receives resolved metadata and can mutate its own copy safely.

Publish every file due for the completed epoch before the first upload call. A failure during serialization remains a file publication failure. A failure during upload leaves the already published local files readable and reaches the caller through the existing writer cleanup path.

### Make Python comment diagnostics deterministic

Continue using Python tokenization to distinguish comments from string contents. Match source headers only in supported forms and positions. Read raw bytes so a decoding offset can map to the file's actual physical line, including after a large prefix. Handle unusable codec declarations and decoding failures per file, and keep processing subsequent arguments. Verify LF and CRLF line numbers, valid encoded sources and standard headers, lookalikes, and subsequent-file diagnostics using isolated fixtures. Run the shared hook entry point with a filename that could otherwise shadow a standard-library module.

Scope the rule to first-party Python and stubs. Keep configuration comments within their existing policy and correct misleading wording in the examples, including references to the wrong tracking backend.

### Give every test layer a distinct responsibility

| Layer | Responsibility | Follow-up evidence |
| --- | --- | --- |
| `tests/unit/` | One contract or small operation with controlled inputs | Experiment ordering and exception identity, mode transitions, selectable loss weighting, tracker validation and reset, published checkpoint atomicity, adapter lifecycle, style scanner inputs. |
| `tests/integration/` | Real in-process composition and interaction using temporary state | Hydra custom components, compatibility with plain modules, tracker substitution across passes, real criterion and optimizer/scheduler resume, weight-only initialization, deterministic multi-partition evaluation, tuning error handling and selection. |
| `tests/e2e/` | Public CLI processes with independently inspectable artifacts | Default and one-batch training, resume, selected-split inference, tuning and its journal. Retain parity checks and assert domain expectations using known inputs. |

Keep test packages importable for recursive discovery on the supported interpreter versions. Keep existing named cases discoverable after moving them. Split workflow modules by responsibility where it makes failures easier to locate, and share only fixture setup across layers. Use subprocess timeouts, captured output, local fixture Git commits, and disabled W&B. Assert the expected exit code for failure cases and the output paths and contents for success cases.

At acceptance, map each requirement to a named test or a specific manual tool check in the change verification notes. Verify full and per-layer discovery in the locked environment. Run both dependency profiles and record the observed test and skip counts. Verify the declared supported Python 3.10, 3.11, and 3.12 range, with the full profile exercised on each supported version. Include Ruff, formatting, ty, pre-commit on all affected files, strict OpenSpec, and the shared comment checker. The assertions and their correspondence to the requirements are the coverage criterion.

## Risks / Trade-offs

- The runtime now has criterion state that can change during training. Gate restoration on compatible criterion settings and exercise both legacy resume and weight-only initialization.
- Explicit weights affect the checkpoint decision when the objective is a reported loss. Test the monitor input with known unequal denominators so the change cannot accidentally alter classification defaults.
- Exact CLI/Python parity is sensitive to thread settings and seeds. Pin those in the parity fixture and use independent reference values for meaningful behavior.
- An offline SDK constructor still has its own storage requirements. Verify adapter calls through mocks and document the backend-specific prerequisites separately from CPU workflow verification.

## Migration Plan

Use the completed `harden-component-contracts` delta as the baseline for the component spec path. Incorporate that completed spec before archiving this follow-up so both sets of requirements are represented. Add the new tests alongside each fix, then move the subprocess cases into their dedicated layer and run the acceptance matrix. Existing recipes can opt into explicit loss weights and custom trackers without changing their current configuration.
