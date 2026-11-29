# Tasks

## 1. MLflow adapter

- [x] 1.1 Implement optional MLflow integration with a standalone Hydra recipe. Verify recorded metrics and artifacts against a local database, run reuse and termination status, and import without the extra.

## 2. Stage events

- [x] 2.1 Implement the shared console and writer event contract. Verify fan-out, local events, diagnostic streams, and failure cleanup.
- [x] 2.2 Instrument training, data preparation, evaluation and tuning. Verify event order and CLI stdout compatibility.

## 3. Acceptance

- [x] 3.1 Document configuration and run CPU tests, static checks, and strict OpenSpec validation.
