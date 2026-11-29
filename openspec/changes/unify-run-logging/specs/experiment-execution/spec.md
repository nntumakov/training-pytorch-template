# Experiment execution delta

## ADDED Requirements

### Requirement: Launch a configured experiment

The generic Hydra launcher SHALL construct an experiment from a configured target or factory and call its run method. The configured experiment SHALL control its own fitting and final evaluation. CLI results SHALL retain the existing metric output format.

#### Scenario: Run an experiment with a custom fitting procedure

- **WHEN** a user selects a Hydra recipe whose experiment target or factory returns a BaseExperiment
- **THEN** the launcher SHALL provide the composed job configuration to the target and run that experiment
- **AND** nested input recipes SHALL stay available as configuration until the experiment instantiates them
- **AND** it SHALL print the metrics returned by that experiment to stdout
- **AND** a custom experiment SHALL run with its own config keys and fitted object type

#### Scenario: Use a bundled experiment recipe

- **WHEN** a user selects the bundled training or tuning recipe through the generic launcher
- **THEN** the launcher SHALL use the same workflow as its existing specialized command
- **AND** the standalone inference command SHALL remain available for evaluation of a supplied checkpoint
