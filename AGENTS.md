# AIHWKit Speedrun

- Use [evolve-performance](.agents/skills/evolve-performance/SKILL.md) for a bounded optimization iteration. Use [maintain-research](.agents/skills/maintain-research/SKILL.md) to verify records, migrate evidence, or refresh a leaderboard. Use [runtime-performance](.agents/skills/runtime-performance/SKILL.md) when the experiment changes an AIHWKit runtime path.
- Use [review-beta-node](.agents/skills/review-beta-node/SKILL.md) for beta review, review progress, and the next user action.
- Run AIHWKit iterations on `auto-evolve` in `aihwkit/.worktrees/auto-evolve`. Use the AIHWKit primary checkout for human review, edits, and staging on `beta-release`.
- Use the local `aihwkit/` symlink to access the primary AIHWKit checkout. Check its `AGENTS.md`, current branch, and Git status before editing there.
- Keep benchmark code under `benchmarks/`, fixed protocols under `protocols/`, and logs or experiment notes under `report/`. Let the implementation repository own production changes and follow its editing and testing instructions.
- Keep the historical SAMP board frozen. Use a new protocol ID for changes to an existing versioned workload, metric, or qualification rule. Admit prospective results through the run record and generator.
- Record blocked, failed, and no-gain outcomes with their evidence where available. Keep every declared sample. Cite the actual reference/candidate build and the validation scope.
- Keep datasets, checkpoints, local credentials, and large generated files outside versioned evidence. Retain a small receipt for external artifacts with versioned references.
- Use Git revisions, versioned protocol IDs, and artifact paths for provenance. Skip checksum generation and validation by default. If an additional hash check seems necessary, explain why and obtain the user's approval before adding it.
- Before handing off changes run `python3 scripts/research.py check`. Run the relevant benchmark or smoke test when changing its execution behavior and state which hardware actually ran. Leave Git commits and pushes to the user unless their applicable instructions explicitly authorize otherwise.
