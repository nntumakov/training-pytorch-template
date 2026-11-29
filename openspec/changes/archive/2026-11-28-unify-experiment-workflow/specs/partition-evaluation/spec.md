# Partition evaluation

## ADDED Requirements

### Requirement: Reusable evaluation entry points

Evaluation SHALL support a fitted model in memory and standalone checkpoint inference. Both SHALL accept a split selection and return per-split metrics, with optional prediction artifacts.

#### Scenario: Evaluate a fitted model in a notebook
- **WHEN** an experiment evaluates its fitted model on validation with export disabled
- **THEN** it SHALL receive validation metrics without requiring a checkpoint or creating prediction files

#### Scenario: Evaluate an equivalent checkpoint from the terminal
- **WHEN** the terminal evaluates a checkpoint containing those weights on the same split with export enabled
- **THEN** it SHALL report equivalent metrics and write the task's prediction artifacts

#### Scenario: Reject an unavailable split
- **WHEN** the caller requests an absent or duplicate split
- **THEN** evaluation SHALL report the offending split before running the model

#### Scenario: Evaluate the training split explicitly
- **WHEN** the caller evaluates the training split with a short final batch
- **THEN** evaluation SHALL process all examples in dataset order

#### Scenario: Seeded stochastic evaluation
- **WHEN** in-memory and checkpoint evaluation use the same weights, recipe, and evaluation seed
- **THEN** model initialization on the checkpoint path SHALL leave the same random sequence for evaluation
