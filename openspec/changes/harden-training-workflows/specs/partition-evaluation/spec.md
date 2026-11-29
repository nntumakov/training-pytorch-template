# Partition evaluation delta

## ADDED Requirements

### Requirement: Reliable partition reporting

Inference SHALL reject empty partitions, report all nonempty partitions at monotonic writer steps, and keep metric inputs on the metric's configured device.

#### Scenario: Evaluate multiple partitions

- **WHEN** a later requested partition has fewer batches than the previous one
- **THEN** the later metrics SHALL use a reporting step greater than the previous one

#### Scenario: Reject an empty data split

- **WHEN** inference encounters a selected partition with no batches
- **THEN** evaluation SHALL fail with the partition name

#### Scenario: Metric device differs from model device

- **WHEN** a built-in TorchMetrics adapter is assigned to another device
- **THEN** both batch and partition updates SHALL supply predictions and targets on that device

### Requirement: Repeatable numbered exports

On successful inference the example exporter SHALL reconcile numbered predictions for each evaluated partition with the current run, preserving other files and unevaluated partitions.

#### Scenario: Re-evaluate a shorter split in the same directory

- **WHEN** the current evaluation exports fewer samples than a previous one
- **THEN** only numbered predictions for the current evaluated samples SHALL remain in that partition
