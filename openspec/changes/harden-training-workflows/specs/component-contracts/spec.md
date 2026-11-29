# Component contracts delta

## ADDED Requirements

### Requirement: Configurable task loops

The standard workflows SHALL allow a Hydra recipe or Python caller to supply a trainer and inferencer factory. The configured implementations SHALL receive the usual runtime components and reuse orchestration, selection and writer ownership.

#### Scenario: Run custom task loops through standard entry points

- **WHEN** a recipe provides a trainer or an inferencer target
- **THEN** the appropriate workflow SHALL use the configured extension during training, final evaluation or standalone inference
- **AND** a recipe with no factory SHALL keep the bundled implementations

### Requirement: Tracking ownership and outcome

Writer adapters SHALL preserve the origin of run associations and backend-specific terminal and capture settings.

#### Scenario: Track standalone inference alongside training

- **WHEN** training and standalone inference use the same directory and MLflow destination
- **THEN** they SHALL retain independent tracking associations
- **AND** training resume SHALL reuse only its own association
- **AND** when a template run ID is known, training SHALL reject an association belonging to a different run

#### Scenario: Report unsuccessful W&B completion

- **WHEN** a W&B session fails or is interrupted
- **THEN** the adapter SHALL pass a nonzero outcome to the backend on close

#### Scenario: Resume a Comet experiment with configured capture

- **WHEN** a Comet experiment is resumed in online or offline mode
- **THEN** its configured automatic capture options SHALL be preserved
