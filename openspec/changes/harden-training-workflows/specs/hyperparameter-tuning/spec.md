# Hyperparameter tuning delta

## ADDED Requirements

### Requirement: Fit-only candidate execution

The built-in search SHALL consume the selected model, checkpoint and validation score from its fitting workflow. Each eligible trial SHALL be judged by its requested validation objective. Final evaluation SHALL run once for the study winner.

#### Scenario: Validate using criterion outputs

- **WHEN** candidate selection requires a criterion output that the final evaluator does not use
- **THEN** valid candidates SHALL remain eligible
- **AND** the study SHALL evaluate only the selected model using the configured final evaluator
