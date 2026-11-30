# Beta review

From the research repository, run `python3 scripts/beta_review.py` to see current progress. The command reads the local AIHWKit checkout through `aihwkit/`. Use `--aihwkit <path>` if the checkout lives elsewhere.

## Review queue

The [queue](../report/beta-review.json) starts with the historical SAMP nodes that have an implementation commit. It reads them in leaderboard order and skips the baseline. Register later nodes in `nodes` with a unique ID and a `source` Git commit. Entries are appended in the order they should be reviewed. An existing node can declare specific prerequisites in `depends_on`, using earlier node IDs.

- `source` records the historical experiment or first implementation commit.
- `candidate` records the exact single commit whose parent-to-commit diff will be applied to beta. The review skill prepares this once the intended code and prerequisites are clear.
- `active` is `null` between reviews. Before applying a candidate on beta, set it to an object with `node` and `beta_base`. Keep it set during human edits or conflict resolution.
- `beta_commit` records the final user-signed commit containing the reviewed patch. Record it after the user commits and clear `active` in the same edit. A node counts as integrated once its recorded commit is reachable from `beta-release`.

Reference the [review skill](../.agents/skills/review-beta-node/SKILL.md) for staging and handoff. Capture test and benchmark evidence alongside the node's report.

## Beta rebuilds

Before rebuilding beta, preserve the current `beta-release` tip and collect the accepted `beta_commit` values in queue order. Apply those reviewed patches after the ordinary beta merge plan on the release candidate. Revalidate the resulting build. If an approved patch conflicts or requires new changes, return that patch to human review. After promotion, record the resulting commits so progress reflects the rebuilt branch.

The dedicated `aihwkit/.worktrees/auto-evolve` checkout has its own index and build outputs. Candidate work can proceed there while a different node is staged for human review in the AIHWKit primary checkout. Beta receives the reviewed, user-signed patches from the queue. A candidate that depends on an earlier review waits for the accepted implementation before its final validation.
