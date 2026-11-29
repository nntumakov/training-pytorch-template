# Experiment execution

## ADDED Requirements

### Requirement: Fitted model and final evaluation

An experiment SHALL obtain a fitted model, evaluate that model with its own evaluation procedure, and return both the model and its final metrics. The extension interface SHALL allow arbitrary fitting procedures and evaluation without a checkpoint or a predefined training runtime.

#### Scenario: Evaluate a model composed from multiple training stages
- **WHEN** a custom experiment trains multiple models and produces a fitted ensemble from them
- **THEN** the experiment SHALL pass that ensemble to final evaluation
- **AND** the result SHALL pair that same ensemble with its metrics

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
