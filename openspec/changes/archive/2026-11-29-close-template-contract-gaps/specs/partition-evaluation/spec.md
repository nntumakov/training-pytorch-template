# Partition evaluation delta

## MODIFIED Requirements

### Requirement: Contiguous prediction export

When export is enabled, inference SHALL number predictions from zero in loader order, independently for every partition. Each export SHALL pair the model's predicted class with the corresponding label as CPU tensors.

#### Scenario: Export predictions after a short last batch

- **WHEN** inference exports a partition of 15 examples with a batch size of 10 into an empty output path
- **THEN** it SHALL write 15 distinct files from `output_0.pth` through `output_14.pth` for the partition

#### Scenario: Export two partitions with known predictions

- **WHEN** two selected partitions produce different known classes and include a short final batch
- **THEN** each partition SHALL have exactly its own expected files, starting at zero
- **AND** each file SHALL match the expected predicted class and label in loader order

## ADDED Requirements

### Requirement: Partition metric verification against known results

The verification suite SHALL assert partition-wide results using independent expected values for known labels and predictions.

#### Scenario: Compute macro accuracy on successive uneven partitions

- **WHEN** the same evaluator runs two partitions with unequal batches and different known class recalls
- **THEN** each result SHALL equal its hand-computed macro accuracy
- **AND** the result for the second partition SHALL reflect only its own examples
