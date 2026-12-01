# Experiment execution

## Purpose

Support a local PyTorch training run that can be configured, inspected, and resumed from a saved epoch.

## Requirements

### Requirement: Local training plots

Completed training runs SHALL emit plots for available loss, quality metrics, learning rates, and gradient norms through the configured writer. A configured local logger SHALL publish PNGs with external tracking disabled. Checkpoints SHALL carry epoch history for plotting on resume.

#### Scenario: Resume and redraw training plots

- **WHEN** a run resumes from a checkpoint containing recorded epochs and completes another epoch
- **THEN** the plots and stored history SHALL reflect the epochs from that checkpoint followed by the resumed epochs
- **AND** the series SHALL exclude records from a later checkpoint that was never loaded

### Requirement: Configurable example training

The training entry point SHALL compose the baseline through Hydra and support a synthetic CPU run with external experiment tracking disabled.

#### Scenario: Run the one-batch example

- **WHEN** the user trains for one epoch with the one-batch dataset config, CPU device, and disabled W&B
- **THEN** training SHALL run an optimizer step and evaluate the validation split without tracker credentials
- **AND** SHALL save the original run config, a numbered checkpoint for the finished epoch, and the best checkpoint according to the validation monitor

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

### Requirement: Independent synthetic data generation

Generating a synthetic split SHALL use a reproducible generator derived from the split name and run seed.

#### Scenario: Load a synthetic split with and without a cache

- **WHEN** the same run seed is used to create or load a named synthetic split
- **THEN** the dataset initialization SHALL leave the run's PyTorch random state unchanged

### Requirement: Fitted model and final evaluation

An experiment SHALL obtain a fitted model, evaluate that model with its own evaluation procedure, and return both the model and its final metrics. The extension interface SHALL allow arbitrary fitting procedures and evaluation without a checkpoint or a predefined training runtime.

#### Scenario: Evaluate a model composed from multiple training stages
- **WHEN** a custom experiment trains multiple models and produces a fitted ensemble from them
- **THEN** the experiment SHALL pass that ensemble to final evaluation
- **AND** the result SHALL pair that same ensemble with its metrics

#### Scenario: Fit raises an error

- **WHEN** an experiment fails to obtain a fitted model
- **THEN** its fitting error SHALL reach the caller and its final evaluator SHALL remain uncalled

### Requirement: Reusable training experiment

Training through the terminal and Python SHALL use the same workflow. A run SHALL leave its input recipe reusable and use fresh runtime state unless resume is requested.

#### Scenario: Run the same recipe from a notebook and the CLI
- **WHEN** both entry points run the same seeded one-batch CPU recipe with tracking disabled
- **THEN** they SHALL produce equivalent model weights and evaluation metrics

#### Scenario: Repeat cells in a notebook
- **WHEN** a notebook executes two runs from a shared recipe with separate output paths
- **THEN** the calls SHALL leave the working directory, caller logging handlers, and Hydra state intact

### Requirement: Training model selection

The standard training experiment SHALL return and evaluate the model selected by its validation policy. With selection disabled it SHALL return and evaluate the model from the last completed epoch.

#### Scenario: The best epoch precedes the last epoch
- **WHEN** the validation monitor selects an earlier epoch
- **THEN** the weights used in final evaluation SHALL match the selected epoch

#### Scenario: Resume follows a different checkpoint history
- **WHEN** training resumes from an earlier epoch, its best weights exist in a numbered checkpoint, and the best-model alias points to a later epoch
- **THEN** the experiment SHALL restore the numbered best weights for final evaluation if no new epoch improves the restored score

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
