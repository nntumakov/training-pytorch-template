# Design

## Context

The existing application logger already uses scoped handlers. Stage helpers publish separately to Python logging and to writers. Training and study evaluation occur after writer teardown. The earlier MLflow change introduces an independent tracking client and a run association file.

## Decisions

- Keep the standard library logger as the source of records. Put structured stage metadata on LogRecord through extra. Keep the event payload and stage context manager in the logger package. Build the writer-facing record in a handler, including the formatted exception where present. Keep the event fields compatible with the existing JSONL and MLflow payloads and add message and context fields.
- Have each workflow own an isolated logger and attach the writer handler only during a bound session. Use one session through fitting and final evaluation for training and tuning. Keep final evaluation diagnostics in that session and preserve existing validation scalar series. Use a console-only stage before an output directory or writer becomes available where setup failures need reporting.
- Traverse configured diagnostic destinations in order and deduplicate identities in a composition. Reporter failures are diagnostic warnings outside the writer handler. Scope unsupported-state tracking to the invocation. Keep the existing add_event extension point and existing writer exports.
- The inherited add_event implementation signals unsupported diagnostics. Handle missing methods and explicit NotImplementedError the same way. Keep backend media text distinct from the diagnostic stream.
- Keep events.jsonl for LocalLogger and use MLflow artifacts for the same payload through its configured tracking client. Provide standalone presets and support explicit user-defined composition in Hydra and Python. Pass acquisition ownership to the experiment.
- Give a Python writer factory the invocation logger and resolved config after snapshot preparation. A factory constructing MLflowLogger passes that config so resume intent and run ID reach the tracking adapter.
- Wrap bounded operations with stage scopes that emit exactly one terminal event and propagate the original error. Use explicit records for checkpoint decisions, counts, and other actions with domain-specific context. Keep handler setup out of datasets and trainers.
- Let Hydra own configuration and snapshots. Bundled recipes select its no-job-logging configuration and direct infrastructure diagnostics to stderr. Put generic target resolution and metric printing in an experiment CLI module. Dedicated commands use the same workflow constructors.
- Launch with an experiment._target_ class or factory that accepts the composed DictConfig as its first positional argument. Instantiate only the experiment node with recursion disabled. Keyword values on the node are available to the target.
- Keep the earlier MLflow OpenSpec change applicable. Its stage requirement describes the initial observable behavior. The new capability specifies the end-to-end stream.

## Risks and trade-offs

- Per-record MLflow artifacts incur backend I/O. Route INFO and higher application diagnostics to writer sinks and keep batch DEBUG records in the rotating file.
- Delivery errors can occur during an original experiment failure. Report them through the other handlers and preserve the original exception and tracking status.
- Preserve the original snapshot, checkpoint layout, metric names, and MLflow association when resuming. Document the expanded event payload and explicit Hydra composition.
