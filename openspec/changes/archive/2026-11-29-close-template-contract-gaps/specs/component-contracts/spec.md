# Component contracts delta

## ADDED Requirements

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
