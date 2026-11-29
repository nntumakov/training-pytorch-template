# Partition evaluation

## Purpose

Keep reported validation and test metrics independent of batch boundaries for stateful metrics, and export one prediction per example.

## Requirements

### Requirement: Validation-based model selection

The baseline SHALL use validation accuracy for checkpoint selection and early stopping. The default test partition SHALL be available through the standalone inference configuration.

#### Scenario: Train with the baseline split configuration

- **WHEN** a baseline training epoch finishes
- **THEN** the trainer SHALL evaluate the validation partition and select the best checkpoint by validation macro accuracy

### Requirement: Stateful partition metrics

The trainer and inferencer SHALL aggregate `PartitionMetric` state over each evaluation partition and reset the state before the next partition.

#### Scenario: Evaluate macro accuracy across uneven batches

- **WHEN** the evaluator receives two differently sized batches from the same partition
- **THEN** the example macro accuracy SHALL equal the result from computing macro accuracy over all their examples together

### Requirement: Contiguous prediction export

When export is enabled, inference SHALL number predictions from zero in loader order, independently for every partition. Each export SHALL pair the model's predicted class with the corresponding label as CPU tensors.

#### Scenario: Export predictions after a short last batch

- **WHEN** inference exports a partition of 15 examples with a batch size of 10 into an empty output path
- **THEN** it SHALL write 15 distinct files from `output_0.pth` through `output_14.pth` for the partition

#### Scenario: Export two partitions with known predictions

- **WHEN** two selected partitions produce different known classes and include a short final batch
- **THEN** each partition SHALL have exactly its own expected files, starting at zero
- **AND** each file SHALL match the expected predicted class and label in loader order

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

### Requirement: Partition metric verification against known results

The verification suite SHALL assert partition-wide results using independent expected values for known labels and predictions.

#### Scenario: Compute macro accuracy on successive uneven partitions

- **WHEN** the same evaluator runs two partitions with unequal batches and different known class recalls
- **THEN** each result SHALL equal its hand-computed macro accuracy
- **AND** the result for the second partition SHALL reflect only its own examples
