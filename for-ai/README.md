# respyra-publication agent control plane

Read this file first. It is a router, not the complete project manual.

## Purpose

`for-ai/` separates AI orchestration from product output. Store durable project
context, skill routing, decisions, verification rules, and agent workflows
here. Keep product source, shipped assets, end-user documentation, and final
deliverables outside this directory.

## Authority order

1. System, developer, and current user instructions.
2. Applicable law, safety, privacy, and external contracts.
3. This repository's verified source, tests, schemas, and configuration.
4. Current canonical documents in `for-ai/`.
5. Historical decisions and external references.

If authorities disagree, stop and surface the conflict. Do not silently choose
the easiest interpretation.

## Read by task

| Need | Read |
| --- | --- |
| Scope, goals, boundaries, architecture, current state | [`PROJECT.md`](./PROJECT.md) |
| Which installed skills apply and in what order | [`SKILLS.md`](./SKILLS.md) |
| Acceptance criteria, commands, gates, evidence limits | [`VERIFICATION.md`](./VERIFICATION.md) |
| Session loop, updates, Git publication, handoff | [`WORKFLOW.md`](./WORKFLOW.md) |
| Rebuild the private waveform CSV or the reviewed browser projection | [RECONSTRUCTION.md](./RECONSTRUCTION.md) |
| Why a durable choice was made or superseded | [`DECISIONS.md`](./DECISIONS.md) |

Do not read every file by default. Read this router, then only what the current
task touches.

## Session loop

Resume the durable project goal and active checklist first. Use the shared
baseline in `SKILLS.md`; GSD owns active phase state when present. Before ending,
leave evidence, blockers, and a concrete next action in that same state owner.

1. Resolve the repository root and inspect Git status before changing anything.
2. State the requested observable outcome and select the task-owned documents,
   skills, and verification gates.
3. Inspect the existing owner before adding code, files, dependencies, or
   abstractions.
4. Make the smallest complete change and preserve unrelated work.
5. Run focused checks, then proportionate integration and publication gates.
6. Update the narrowest canonical control-plane file when a durable fact
   changed.
7. Report evidence, limitations, commit/remote state, and any blocker.

## New-project state

Created: 2026-11-26
Repository: https://github.com/GeorgeFejer91/respyra-publication
Visibility at initialization: public

The study source is maintained in [Respyra 2.0](https://github.com/GeorgeFejer91/respyra-2.0).
The publication site is built from `main:/docs` on GitHub Pages.
