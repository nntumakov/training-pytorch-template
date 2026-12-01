# Component contracts delta

## ADDED Requirements

### Requirement: Composable MLflow writer

The template SHALL provide an optional standalone MLflow writer for metrics, artifacts, and run events using an explicit tracking client. The MLflow Hydra recipe SHALL select only the MLflow writer. A custom recipe SHALL be able to select both destinations through `ComposedLogger`.

#### Scenario: Record an isolated run

- **WHEN** a run selects MLflow using a local tracking database
- **THEN** it SHALL publish phase-qualified metrics at their steps and attach emitted artifacts to its own run
- **AND** it SHALL preserve the caller's active MLflow run
- **AND** the MLflow recipe SHALL leave local experiment logging to an explicitly configured local writer

#### Scenario: Resume a tracked training run

- **WHEN** training resumes from a checkpoint with an MLflow run association
- **THEN** the writer SHALL reuse that run on the same tracking destination
- **AND** successful, failed, and interrupted executions SHALL record the corresponding terminal status

#### Scenario: Resume with distinct tracking destinations

- **WHEN** a composed writer tracks the same training invocation in distinct MLflow tracking destinations or experiments
- **THEN** each destination SHALL retain and resume its own run association regardless of writer order

#### Scenario: Optional dependency is absent

- **WHEN** an environment without the MLflow extra selects its writer
- **THEN** it SHALL receive an installation diagnostic
- **AND** other writers SHALL remain available

### Requirement: Run stage events

Training, evaluation, and tuning SHALL report named stage events through Python logging. An active writer SHALL be able to record the same event with structured details.

#### Scenario: Follow a run from the console

- **WHEN** a CPU workflow prepares data, processes a training epoch or evaluation split, or completes a tuning trial
- **THEN** its console diagnostics SHALL identify the operation and relevant split, epoch, or trial
- **AND** CLI metric output SHALL remain separate from diagnostics

#### Scenario: Keep run diagnostics with artifacts

- **WHEN** a workflow uses a local writer directly or includes one in a composition
- **THEN** the local destination SHALL record structured run events
- **AND** a composed writer SHALL dispatch the event to its configured destinations without adding duplicate console handlers

## MODIFIED Requirements

### Requirement: Independent verification layers

The project SHALL provide separately discoverable unit, integration, and end-to-end suites. Whole-suite discovery SHALL include all three layers. CPU end-to-end tests SHALL run public entry points in subprocesses with temporary dataset, Git, Hydra and output paths, timeouts, and failure diagnostics.

#### Scenario: Run both dependency profiles

- **WHEN** the dev profile runs whole-suite discovery
- **THEN** the suite SHALL skip only tests that require the optional Optuna or MLflow SDKs
- **AND** the dev,tuning,mlflow profile SHALL execute those tests alongside the other layers

#### Scenario: Verify an expected behavior shared by both entry points

- **WHEN** terminal and Python workflows share a checkpoint, inference, or selection implementation
- **THEN** their end-to-end checks SHALL compare their outputs to each other and assert the independent invariants specified by the relevant capability
