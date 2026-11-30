---
name: evolve-performance
description: Run a bounded efficiency research iteration from a measured bottleneck through one candidate, matched validation, and an experiment record. Use for auto-evolve, profiling-led optimization, and benchmark-backed follow-up experiments.
---

# Evolve performance

Use Git revisions, versioned protocol IDs, and artifact paths for provenance. Skip checksum generation and validation by default. If an additional hash check seems necessary, explain why and obtain the user's approval before adding it.

1. Read the [leaderboard](../../../README.md#performance-leaderboard), relevant [protocol](../../../protocols/), and related [reports](../../../report/). Identify the bottleneck and the smallest candidate that tests a measurable hypothesis. For runtime changes, apply the [device-agnostic design principle](../runtime-performance/SKILL.md#device-agnostic-optimization) when selecting the approach. A historical record proposes a lead. Establish gains with fresh matched measurements against the shared baseline package.
2. Use the requested workload and available budget. Resolve or prepare the [shared AIHWKit baseline build](../runtime-performance/SKILL.md#shared-baseline-build) for the reference arm. Record the two arm commands, implementation revisions, build references, metric direction, correctness tests, and stop condition before spending on a full run. Create the draft with `python3 scripts/research.py new-run`.
3. For AIHWKit iterations, read `aihwkit/AGENTS.md` and work in `aihwkit/.worktrees/auto-evolve` on `auto-evolve`. Edit, stage, build, and test in that worktree. Use its local extension and preserve its existing changes. The primary checkout is used for beta review. For AIHWKit native work, apply the [runtime-performance skill](../runtime-performance/SKILL.md). Reuse equivalent completed prerequisites where provenance matches. Local review and a small diagnostic can still advance a run when GPU access or required inputs are missing.
4. Once the implementation is ready, run the separate [pre-commit interface review](../runtime-performance/SKILL.md#pre-commit-interface-review) and simplify the candidate before final validation. Validate semantics before qualifying speed. Collect matched samples in both arm orders under the fixed protocol, including variance and setup or memory effects that could change the interpretation. Retain original raw samples and failed attempts. Diagnose a concrete failure before retrying within the available budget.
5. Finish the [run record](../../../docs/run-records.md) with `blocked`, `failed`, `no_gain`, or `qualified`. Give any proposed follow-up an evidence-backed reason. Regenerate the board with `python3 scripts/research.py render` and run `python3 scripts/research.py check`.

Route beta review through [review-beta-node](../review-beta-node/SKILL.md) once a native candidate is ready.

An iteration ends when the hypothesis is decided or the authorized budget is reached. If a user authorizes multiple iterations, use the last matched result and remaining budget to select the next independent hypothesis. A skill invocation alone does not provision compute, expand the run budget, or grant publishing access.
