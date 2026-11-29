# component-contracts Specification

## Purpose

Give template users stable extension points for logging, model and loss modules, and metric aggregation across training and inference.

## Requirements

### Requirement: Separate training and inference abstractions

The template SHALL expose separate abstract training and inference loops that require a task-specific batch step. The bundled trainer and inferencer SHALL implement these contracts for the existing classification recipe.

#### Scenario: Extend standalone inference for a different task

- **WHEN** a custom inference step evaluates data with task-defined batch fields and exports predictions
- **THEN** the shared loop SHALL apply the selected split and inference mode
- **AND** the output offsets SHALL advance by the task's reported prediction counts

### Requirement: Experiment writer lifecycle

The training runtime SHALL use a shared writer contract for setting the step and phase, recording scalar metrics and checkpoints, and closing the run. The existing W&B and Comet ML writers SHALL implement that contract.

#### Scenario: Configure local and remote destinations explicitly

- **WHEN** a recipe selects a local logger or a composition that includes one
- **THEN** the local logger SHALL persist scalar events, media, figures and structured artifacts to its output directory
- **AND** the composition SHALL deliver supported events to each configured child and close each acquired child exactly once

#### Scenario: Select a writer with no local destination

- **WHEN** the experiment uses a remote or custom writer without a local logger
- **THEN** the experiment SHALL emit events through that writer
- **AND** the experiment SHALL leave local log artifacts to the configured destinations

#### Scenario: Log the same media with different adapters

- **WHEN** a writer receives named scalars or media at a configured step and phase
- **THEN** the shared writer implementation SHALL apply namespacing and prepare image, audio, histogram, text and table payloads for supported backend operations
- **AND** adapters SHALL dispatch the prepared data through their SDK

#### Scenario: Use another writer
- **WHEN** a recipe supplies a writer implementing the shared contract
- **THEN** training SHALL report steps and scalars, use that writer for checkpoint logging when enabled, and close it after success or failure
- **AND** the runtime SHALL require only the shared writer operations after construction

#### Scenario: Publish a checkpoint locally
- **WHEN** training writes a checkpoint
- **THEN** the checkpoint SHALL exist before the writer receives its path
- **AND** disabling checkpoint uploads SHALL preserve local checkpoint creation and skip writer uploads

#### Scenario: Release a writer when setup or training fails
- **WHEN** an acquired writer has to close after setup or training fails
- **THEN** it SHALL close once and the original failure SHALL reach the caller even if cleanup also fails

#### Scenario: A successful fit cannot close its writer
- **WHEN** fitting succeeds but closing the writer fails
- **THEN** the experiment SHALL report the close failure to the caller

#### Scenario: Disable W&B in a notebook
- **WHEN** a training recipe disables W&B while the caller has an active W&B run
- **THEN** the caller's active run SHALL remain available after training finishes

### Requirement: Model and loss extension points

The template SHALL expose separate abstract PyTorch modules for models and losses. Each SHALL support task-defined forward arguments and named tensor outputs. A loss used with the example trainer SHALL provide the differentiable total under `loss`.

#### Scenario: Use a model and loss with custom batch fields
- **WHEN** a task provides model and loss subclasses using its own named inputs and tensor outputs
- **THEN** those modules SHALL participate in ordinary PyTorch device movement, backpropagation, and state serialization
- **AND** the trainer SHALL consume their named outputs through the existing batch contract

#### Scenario: Use an existing PyTorch module
- **WHEN** a recipe supplies a plain PyTorch module that satisfies the batch contract
- **THEN** training and inference SHALL accept the module without requiring template inheritance

#### Scenario: Load the baseline checkpoint after migration
- **WHEN** an existing recipe loads baseline weights saved before the base classes were added
- **THEN** the unchanged model target SHALL load its state dictionary in strict mode
- **AND** the existing training checkpoint SHALL remain usable for completed-epoch resume

### Requirement: Metric tracker aggregation contract

Training and inference SHALL use a common metric tracker interface for named scalar updates, batch updates, reset, and result access. The default tracker SHALL preserve weighted scalar means, per-batch metric means, and partition-wide computation for stateful metrics.

#### Scenario: Evaluate two partitions of uneven batches
- **WHEN** the tracker receives weighted scalar updates and stateful metric updates over uneven batches
- **THEN** it SHALL expose the weighted scalar mean and the metric computed over the whole partition
- **AND** a reset SHALL clear accumulated scalars and metric state before the next partition

#### Scenario: Query the registered results
- **WHEN** the caller requests the names, a single average, or a snapshot of results
- **THEN** it SHALL receive standard Python names and scalar values through the public interface
- **AND** a previously returned snapshot SHALL stay unchanged after subsequent updates

#### Scenario: Compare scalar and batch reductions
- **WHEN** scalar values 1 and 3 have respective weights 2 and 1, and an ordinary batch metric reports values 1 and 3 for those batches
- **THEN** the scalar mean SHALL be 5/3 and the ordinary metric mean SHALL be 2

#### Scenario: Invalid metric updates
- **WHEN** a scalar update targets an unregistered name, supplies an invalid weight, or contains a tensor with other than one element
- **THEN** the tracker SHALL raise `KeyError` for an unknown name or `ValueError` for a bad weight or element count
- **AND** the rejected update SHALL leave the previous result intact

#### Scenario: A stateful metric receives a direct scalar update
- **WHEN** a caller tries to write a scalar into a registered partition metric
- **THEN** the tracker SHALL raise `ValueError` and retain that metric's state

#### Scenario: Report a completed validation partition
- **WHEN** validation completes and reports its metrics
- **THEN** logging and the returned metrics SHALL use the same snapshot

### Requirement: Python explanation style

First-party Python code SHALL use docstrings or developer documentation for explanations. A source check SHALL reject ordinary comments and commented-out code in package sources, entry points, and tests. It SHALL accept standard Python headers and the documented tool directives.

#### Scenario: Check a new Python file
- **WHEN** a new source file contains a trailing explanation and a hash inside a docstring
- **THEN** the check SHALL report the trailing comment with its path and line
- **AND** it SHALL accept the hash inside the docstring

### Requirement: Discoverable component and workflow tests

The automated CPU suite SHALL preserve the existing behavior regressions and discover component and workflow tests with the standard unittest command. Only tests that require Optuna SHALL be skipped when the tuning extra is absent.

#### Scenario: Verify CLI and Python equivalence
- **WHEN** the suite runs equivalent seeded recipes through the CLI and Python entry points
- **THEN** it SHALL compare model weights and relevant evaluation metrics and check emitted checkpoint and prediction artifacts
- **AND** the profile with the tuning extra SHALL verify study selection and journal output

### Requirement: Criterion phase and loss aggregation

The standard trainer SHALL put the model and criterion in the mode of each pass. It SHALL use the task's reduction weight for reported batch mean losses. Existing classification recipes SHALL continue to weight those means by label count.

#### Scenario: Evaluate a stateful loss between training epochs

- **WHEN** the trainer trains, validates, and trains again with a criterion containing a mode-dependent module
- **THEN** the criterion SHALL be in training mode, evaluation mode, and training mode respectively
- **AND** validation SHALL preserve its running statistics and execute with gradients disabled

#### Scenario: Report losses for a custom batch schema

- **WHEN** two batches using task-defined fields have configured weights 2 and 1 and report means 1 and 3
- **THEN** each configured mean in the example SHALL aggregate to 5/3
- **AND** checkpoint selection by the reported validation loss SHALL use the weighted result

### Requirement: Metric tracker substitution

The training and inference runtimes SHALL accept a caller-supplied tracker implementing the public aggregation contract. Default construction SHALL continue to use the bundled tracker. Each evaluation partition SHALL reset the supplied tracker before its first batch and use one result snapshot at its reporting boundary.

#### Scenario: Use alternate trackers for a full run

- **WHEN** a caller supplies independent trackers to training, validation, and inference
- **THEN** each tracker SHALL receive the corresponding resets, batches, and reads through its public operations
- **AND** validation reporting and returned metrics SHALL represent the same snapshot

### Requirement: Writer adapter acquisition and metadata

A writer adapter SHALL release any backend handle it has acquired if its own setup fails. The training recipe SHALL pass an independent project configuration container with resolved interpolation values to the configured writer.

#### Scenario: Backend initialization fails after acquiring a handle

- **WHEN** Comet acquires an experiment and setting its name or parameters raises
- **THEN** the adapter SHALL end that experiment exactly once and propagate the original error
- **AND** if ending it fails, the adapter SHALL log the cleanup error and propagate the original error

#### Scenario: Open or resume a local Comet run

- **WHEN** a recipe selects offline Comet
- **THEN** the adapter SHALL select the corresponding offline constructor without interactive login
- **AND** resume SHALL pass the run ID from the existing project snapshot

#### Scenario: The selected backend SDK is unavailable

- **WHEN** the selected Comet adapter cannot import its SDK
- **THEN** construction SHALL raise an actionable dependency error before returning a writer

#### Scenario: Construct a custom writer with an interpolated recipe

- **WHEN** the configured scheduler step size interpolates the epoch length
- **THEN** the custom writer SHALL receive that numeric value in its independent configuration container
- **AND** mutations of the container SHALL leave the caller's recipe and runtime settings intact

### Requirement: Executable component references

Contributor references SHALL show where the train and inference runtimes consume model outputs, named losses, tracker updates, and logging hooks. The partition metric example SHALL identify the lifecycle used to produce reported results.

#### Scenario: Follow the partition metric and logging guides

- **WHEN** a contributor follows the lifecycle example and customizes a partition metric and a batch logging hook
- **THEN** the validation result SHALL include the metric's computed scalar
- **AND** the hook SHALL receive the real split name and the final batch for that split

### Requirement: Accurate Python comment diagnostics

The shared check SHALL reject explanatory comments in first-party Python, accept the documented source headers and machine directives, and report the original path and line for malformed sources. One malformed file SHALL leave subsequent files eligible for checking.

#### Scenario: Scan multiple malformed files

- **WHEN** a batch includes an invalid byte on line 5001, an unusable encoding declaration, and a later file containing an ordinary comment
- **THEN** the check SHALL exit unsuccessfully with a path and accurate line for each input
- **AND** the output SHALL include the later file's violation and omit a Python traceback

#### Scenario: Distinguish headers from ordinary text

- **WHEN** a file contains a valid source header or a documented directive
- **THEN** the check SHALL accept it at its permitted location
- **AND** it SHALL reject an ordinary explanatory comment containing header-like text

### Requirement: Independent verification layers

The project SHALL provide separately discoverable unit, integration, and end-to-end suites. Whole-suite discovery SHALL include all three layers. CPU end-to-end tests SHALL run public entry points in subprocesses with temporary dataset, Git, Hydra and output paths, timeouts, and failure diagnostics.

#### Scenario: Run both dependency profiles

- **WHEN** the dev profile runs whole-suite discovery
- **THEN** the suite SHALL skip only Optuna-dependent tests
- **AND** the dev,tuning profile SHALL execute those tests alongside the other layers

#### Scenario: Verify an expected behavior shared by both entry points

- **WHEN** terminal and Python workflows share a checkpoint, inference, or selection implementation
- **THEN** their end-to-end checks SHALL compare their outputs to each other and assert the independent invariants specified by the relevant capability
