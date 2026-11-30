---
name: maintain-research
description: Audit and organize performance research records, import evidence, and regenerate the leaderboard from validated run records. Use for stale reports, migration, duplicate runs, provenance checks, and leaderboard maintenance.
---

# Maintain research

Use Git revisions, versioned protocol IDs, and artifact paths for provenance. Skip checksum generation and validation by default. If an additional hash check seems necessary, explain why and obtain the user's approval before adding it.

- Start with `python3 scripts/research.py check` and read the [record format](../../../docs/run-records.md) for the affected scope. Resolve stale generated output by regenerating it. Repair source fields only when supported by the original evidence.
- Keep imported decisions and original samples intact. Add correction notes or a new run ID when a claim or method changes. Check actual timing fields, scope, metric direction, exact reference build and environment before comparing records.
- Preserve blocked, failed, and no-gain outcomes and link relevant evidence. A local receipt can point to an immutable external artifact with its version and access requirements. Keep old reports discoverable when replacing a summary.
- Preserve the historical SAMP displayed maximum and its separately prespecified confirmatory result. Record a new environment, workload, or metric under its own prospective protocol rather than extending the frozen history.
- Regenerate the README leaderboard with `python3 scripts/research.py render` and run `python3 scripts/research.py check`. Report what was verified offline, results that need GPU qualification, and missing evidence that affects any claim.
