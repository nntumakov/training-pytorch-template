# Design

## Context

Trainer and inference loops already consume tensor dictionaries. Their dependencies enter through package imports, loader factories and the epoch policy inside the Hydra experiment.

## Goals / Non-Goals

Share optimization, validation, selection and resume. Keep data schemas, decoding, model choices and remote services outside the core.

## Decisions

- Move the epoch policy into the trainer package. The experiment supplies resolved settings for compatibility checks and handles presentation. Plain Python uses mappings and caller-owned components.
- Defer optional imports to the adapters that consume them. Preserve package-level targets for existing recipes.
- Expose a forward hook and allow a DataLoader recipe to supply its own collator. Retain the example collator as the fallback.

## Risks / Trade-offs

Import order can hide optional dependencies. A clean Python process blocks research packages while exercising training and inference. The Python caller owns component creation, the output directory and writer lifetime. Hydra continues to manage those for its workflows.
