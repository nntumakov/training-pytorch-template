# Run logging delta

## Purpose

Route the diagnostics of a configured experiment to independent consumers and retain enough context to understand completed, failed, and interrupted runs.

## ADDED Requirements

### Requirement: A single application log stream

Application diagnostics SHALL use standard Python logging. The workflow SHALL own its handlers for one invocation. Each handler SHALL apply its own format and level. CLI metrics SHALL remain on stdout and application diagnostics SHALL go to stderr.

#### Scenario: Publish structured and ordinary diagnostics

- **WHEN** application code publishes a named stage event or an ordinary INFO, WARNING, or ERROR record on the run logger
- **THEN** the console and run log, when configured, SHALL each receive the record once
- **AND** each configured writer that supports diagnostics SHALL receive one record with UTC time, level, logger name, message and, where provided, event name, run or invocation context, stage fields, and exception text
- **AND** application DEBUG records SHALL be available to the run file

#### Scenario: Run alongside Hydra or a caller logger

- **WHEN** a bundled CLI creates a Hydra job or a Python caller configures its own root handlers
- **THEN** the application stream SHALL be independent of root handlers and Hydra job logging
- **AND** bundled Hydra jobs SHALL retain configuration snapshots and reserve stdout for metric output during normal runs
- **AND** bundled Hydra jobs SHALL omit Hydra's job log file
- **AND** ending the application run SHALL preserve the caller's logging configuration

### Requirement: Independent writer destinations

LocalLogger and MLflowLogger SHALL remain selectable independently. Explicit composition SHALL dispatch diagnostics and existing experiment data to both. The writer lifecycle SHALL cover fit and final evaluation for the built-in fitted workflows.

#### Scenario: Send one run to LocalLogger and MLflowLogger

- **WHEN** a user composes the two writers through a Hydra recipe or Python and runs a training experiment
- **THEN** LocalLogger SHALL persist structured diagnostics in events.jsonl and MLflow SHALL retain the equivalent records as artifacts of the tracked run
- **AND** fit, final evaluation, and terminal outcome SHALL belong to the same writer session
- **AND** training resume SHALL continue to reuse the original MLflow run association and checkpoint selection SHALL preserve its validation policy
- **AND** diagnostic delivery during final evaluation SHALL preserve the existing validation scalar series and steps

#### Scenario: Fail or interrupt final evaluation

- **WHEN** final evaluation raises an error or a keyboard interrupt
- **THEN** the terminal stage record SHALL be delivered before writer teardown
- **AND** the MLflow status SHALL be FAILED or KILLED respectively and the original exception SHALL reach the caller
- **AND** standalone inference with a writer SHALL continue to report its partition scalars

#### Scenario: Compose an unsupported or failing destination

- **WHEN** a destination does not implement diagnostic delivery or reports it as unsupported
- **THEN** it SHALL produce one warning for that destination per invocation and other destinations SHALL continue
- **AND** a diagnostic delivery error SHALL be visible on the application diagnostic stream and SHALL neither block delivery to other destinations nor replace the experiment outcome
- **AND** a delivery warning SHALL remain outside writer dispatch to avoid recursion
- **AND** a shared destination instance reachable through nested compositions SHALL receive each record once

### Requirement: Bounded workflow stages

The bundled workflows SHALL describe setup and significant stages through named records with available run, split, epoch, or trial context. Stages with a start record SHALL publish a completed, failed, or interrupted outcome where the process can unwind, with elapsed time.

#### Scenario: Train and select a fitted model

- **WHEN** a CPU training run prepares data and model, trains an epoch, validates partitions, publishes a checkpoint or restores weights, and evaluates its fitted model
- **THEN** diagnostics SHALL identify each of those actions and the selection or stopping decision
- **AND** an error or keyboard interruption SHALL identify the affected stage and preserve the original outcome
- **AND** errors before the writer or output directory becomes available SHALL remain visible on stderr

#### Scenario: Evaluate or tune

- **WHEN** a standalone inference run evaluates selected partitions or a study executes trials and evaluates its winner
- **THEN** diagnostics SHALL identify checkpoint initialization where applicable, evaluated partitions, export counts, trial outcomes and selected trial where applicable
- **AND** the study and trial diagnostics SHALL be associated with their respective invocation contexts
