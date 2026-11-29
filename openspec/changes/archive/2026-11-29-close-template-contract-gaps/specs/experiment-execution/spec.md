# Experiment execution delta

## MODIFIED Requirements

### Requirement: Completed-epoch resume

Training SHALL resume after the epoch recorded in a saved checkpoint. Each checkpoint file SHALL be published only after serialization completes. All local checkpoints due for a completed epoch SHALL be published before notifying an artifact backend.

#### Scenario: Resume an existing run

- **WHEN** the user specifies a checkpoint from the existing run directory
- **THEN** training SHALL load the model and compatible optimizer and scheduler states and start at the next epoch
- **AND** SHALL restore the early-stopping counter when present for the same monitor and reuse the original run ID
- **AND** SHALL save a separate config and Git snapshot for the resumed invocation
- **AND** SHALL preserve the original config and Git snapshot bytes

#### Scenario: Resume with a different monitor

- **WHEN** the requested selection metric or direction differs from the saved monitor
- **THEN** training SHALL initialize the best value and patience count for the requested monitor

#### Scenario: Interruption between checkpoints

- **WHEN** training is interrupted before another completed-epoch checkpoint is published
- **THEN** the previous completed checkpoint SHALL remain available for resume

#### Scenario: Resume with changed optimizer or scheduler settings

- **WHEN** either recipe section differs from the stored section
- **THEN** training SHALL restore model weights and initialize both optimizer and scheduler state from the new recipe

#### Scenario: Artifact reporting fails on a completed epoch

- **WHEN** both a best and a numbered checkpoint are due and reporting the first artifact raises
- **THEN** both local checkpoints SHALL be readable and carry the completed epoch
- **AND** the reporting error SHALL reach the caller after the writer has been closed

### Requirement: Fitted model and final evaluation

An experiment SHALL obtain a fitted model, evaluate that model with its own evaluation procedure, and return both the model and its final metrics. The extension interface SHALL allow arbitrary fitting procedures and evaluation without a checkpoint or a predefined training runtime.

#### Scenario: Evaluate a model composed from multiple training stages
- **WHEN** a custom experiment trains multiple models and produces a fitted ensemble from them
- **THEN** the experiment SHALL pass that ensemble to final evaluation
- **AND** the result SHALL pair that same ensemble with its metrics

#### Scenario: Fit raises an error

- **WHEN** an experiment fails to obtain a fitted model
- **THEN** its fitting error SHALL reach the caller and its final evaluator SHALL remain uncalled

## ADDED Requirements

### Requirement: Compatible stateful criterion resume

A training checkpoint SHALL preserve criterion state when present. Resume SHALL restore that state for a compatible criterion and SHALL accept legacy checkpoints without criterion state. Model weights SHALL remain independently loadable.

#### Scenario: Resume a criterion with running statistics

- **WHEN** a compatible criterion resumes from a checkpoint containing its training state
- **THEN** its next training batch SHALL see the saved running statistics
- **AND** a legacy checkpoint with only the original fields SHALL resume with the newly constructed criterion state

### Requirement: Baseline recipe verification

The CPU verification suite SHALL exercise the standard baseline dataset and transform recipe as well as the one-batch preset. It SHALL verify optimizer updates, full validation, and separate test evaluation.

#### Scenario: Train the concatenated example for one loader-length epoch

- **WHEN** the standard recipe trains on 35 examples with batch size 10, loader-length epochs, and an explicit scheduler step size
- **THEN** the epoch SHALL take three optimizer steps and validate on all 15 validation examples
- **AND** the test split SHALL remain unmaterialized until standalone inference requests it

### Requirement: Weight-only initialization

A new run started with pretrained weights SHALL use those weights at its first training step and initialize a fresh optimizer and scheduler. It SHALL create a new run snapshot.

#### Scenario: Initialize a fresh recipe from either weight format

- **WHEN** the new run loads a bare state dict or a training checkpoint with the same model weights
- **THEN** both formats SHALL yield those weights before the first update and an optimizer and scheduler at their fresh-run positions
