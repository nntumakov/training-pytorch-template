# OpenSpec workflow

The project uses OpenSpec's `spec-driven` schema. Current behavior is recorded in `openspec/specs/`. Proposed changes live under `openspec/changes/<name>/`, with separate proposal, design, delta specs, and tasks. Completed changes can be archived into `openspec/changes/archive/` after their spec deltas are applied.

## CLI

The checked-in Codex skills target OpenSpec 2.1.1. Its npm release requires Node.js 22.20 or newer. To put the CLI on PATH for the generated skills:

```bash
npm install --global @fission-ai/openspec@2.1.1
openspec --version
openspec list --specs
openspec validate --specs --strict
```

Without a global install, the same CLI can be invoked as
`npx --yes @fission-ai/openspec@2.1.1 <command>`. Set
`OPENSPEC_TELEMETRY=0` to disable CLI telemetry if desired.

## Codex

The project-scoped integration is already initialized under `.agents/skills/`.
Open the repository in Codex and select a skill from the picker. In clients that accept skill mentions, use the corresponding `$openspec-…` name.

1. Use `$openspec-explore` to investigate ideas, or `$openspec-propose` to draft a named change.
2. Use `$openspec-apply-change` to implement the chosen change. Check the acceptance scenarios against the affected Python entry points as well as running static checks.
3. Use `$openspec-archive-change` to incorporate the spec deltas and archive the completed change.

## Artifacts and verification

| Artifact | Content |
| --- | --- |
| `proposal.md` | Motivation, behavior being changed, and affected capabilities |
| `design.md` | Decisions, alternatives considered, and compatibility or migration details |
| `specs/<capability>/spec.md` | Requirement deltas and scenarios that can be verified |
| `tasks.md` | Implementation and verification steps, with completed work checked off |

Use a stable kebab-case name for a change. Describe the expected behavior and a concrete scenario in its capability delta. Keep architecture rationale in the design or [Architecture](architecture.md). For changes to experiments, include the entry point, overrides, fixture, expected metric or artifact, and any environment dependency in the verification steps.

```bash
openspec context --json
openspec list
openspec status --change <name>
openspec validate <name> --strict
openspec validate --specs --strict
```

Use `$openspec-update-change` when scope or decisions change during work. Use `$openspec-sync-specs` to apply deltas while keeping a change open. Archive after verifying the implementation against the scenarios. Direct fixes can follow the requested workflow, with the baseline spec kept consistent if a covered behavior changes.
