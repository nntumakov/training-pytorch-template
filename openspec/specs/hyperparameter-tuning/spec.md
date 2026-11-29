# hyperparameter-tuning Specification

## Purpose

Obtain a fitted model through a bounded search and keep its trial evidence distinct from its final evaluation.

## Requirements

### Requirement: Plot the validation objective

A completed persistent study with an eligible trial SHALL emit a plot of successful validation scores and the best score so far through its configured study writer. The default local study writer SHALL publish that plot as a PNG.

#### Scenario: Inspect a completed study

- **WHEN** a persistent study finishes after successful and unsuccessful trials
- **THEN** the plot SHALL identify successful scores by their original trial numbers
- **AND** its running best line SHALL follow the configured direction

### Requirement: Bounded built-in search

The built-in search SHALL accept a training recipe, search space, sampler seed, trial budget, and validation objective with an explicit direction. Each candidate SHALL start with fresh runtime state and isolated outputs.

#### Scenario: Search a numeric and categorical setting
- **WHEN** a study declares a learning-rate range, categorical choices, and a budget of three
- **THEN** it SHALL attempt at most three candidates
- **AND** it SHALL leave the base recipe and earlier candidate artifacts intact

#### Scenario: Reject an invalid search
- **WHEN** the budget, direction, validation split, final split selection, distribution, config path, or validation objective is invalid
- **THEN** the study SHALL report the offending input before training candidates
- **AND** it SHALL leave candidate directories and held-out data untouched

### Requirement: Evaluate the selected fitted model

The built-in search SHALL select a model using finite validation scores and evaluate that model after selection on the configured final splits. Held-out test data SHALL be used only in final evaluation.

#### Scenario: Validation and final evaluation differ
- **WHEN** the best-scoring candidate is selected
- **THEN** the experiment SHALL return that candidate's fitted model and the metrics computed in final evaluation
- **AND** trial scores SHALL remain available separately

#### Scenario: Minimize validation loss
- **WHEN** the objective names a configured validation loss
- **THEN** the study SHALL compare the loss recorded at the selected checkpoint for each trial

#### Scenario: No validation examples
- **WHEN** a candidate processes no validation batches
- **THEN** the candidate SHALL be ineligible for selection

### Requirement: Inspectable trial history

The built-in study SHALL record candidate parameters, status, and available scores and artifact references. With persistent output enabled, finished trial records SHALL stay readable after interruption.

#### Scenario: A candidate fails or reports a non-finite score
- **WHEN** a candidate cannot produce a valid validation score
- **THEN** it SHALL be recorded as ineligible and the study SHALL continue within budget
- **AND** if no eligible candidate exists the experiment SHALL report that it could not produce a fitted model

#### Scenario: Read the artifacts of every successful candidate
- **WHEN** a persistent study completes with at least two successful candidates
- **THEN** each successful record SHALL point into its own candidate directory
- **AND** the resolved candidate settings SHALL match its recorded parameters and its selected checkpoint SHALL record the reported validation objective
- **AND** the winner SHALL follow the requested direction applied to the recorded eligible validation scores

#### Scenario: The command finishes without an eligible candidate
- **WHEN** every candidate of a persistent CLI study receives no validation batches
- **THEN** the command SHALL exit unsuccessfully and the journal SHALL contain the failed candidates and a null winner
- **AND** final evaluation SHALL never create or load held-out data
