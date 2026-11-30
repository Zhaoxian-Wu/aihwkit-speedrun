---
name: review-beta-node
description: Report beta-review progress or prepare one AIHWKit Speedrun node in the beta-release index for human review. Use for next-step questions, staged review, and recording the user's accepted beta commit.
---

# Review a beta node

Run `python3 scripts/beta_review.py` from this research repository for progress or next-step questions. Report the integrated/total count, active or next node, checkout state, and the specific action the user needs to take now. A status request is read-only.

## Prepare one node

1. Read the [review queue format](../../../docs/beta-review.md), AIHWKit's `AGENTS.md`, and the [leaderboard](../../../README.md#performance-leaderboard). Start with the next queued node and verify its prerequisites are on beta. Use the historical commit to locate the experiment. Prepare a native candidate on `auto-evolve` in the dedicated worktree `aihwkit/.worktrees/auto-evolve` when the archived patch is an overlay or lacks production integration. Check that the candidate uses the normal production call path and remove any experiment-only A/B parameters or guards before staging. Use the [shared baseline build](../runtime-performance/SKILL.md#shared-baseline-build) for performance validation against the separately built candidate. Record the candidate in the queue. Use Git IDs and evidence paths. Ask the user before adding any hash checks.
2. For an authorized staging request, inspect the primary AIHWKit checkout, its staged and unstaged changes, untracked paths that could collide, and worktree ownership of `beta-release`. Preserve existing work before switching, with its original index split. A dirty checkout or in-progress Git operation requires resolving the existing work first. If beta is held by another worktree, verify it is clean and detach it as required by AIHWKit's worktree rule.
3. Check out `beta-release` in the AIHWKit primary checkout. Record the active node and the current beta base in `report/beta-review.json` before applying the patch. Apply only that candidate with `git -c rerere.enabled=false cherry-pick --no-commit <candidate>`. On a conflict, identify the paths, present the proposed resolution, and wait for human review. For a clean application, run `git diff --cached --check` and review the complete staged diff. Leave beta HEAD at the recorded base for the user to review.
4. Tell the user to review or edit Staged Changes and stage their intended amendments. Once the index represents the intended changes, run the separate [pre-commit interface review](../runtime-performance/SKILL.md#pre-commit-interface-review) on the staged diff, including a check for experiment-only switches. Verify that runtime eligibility follows the [device-agnostic design principle](../runtime-performance/SKILL.md#device-agnostic-optimization). Repeat the applicable review for amendments that change interfaces or runtime eligibility.
5. Rebuild as needed and run the required tests on the resulting patch, including executed real-GPU CUDA coverage. Retest amendments that affect validation. Provide the sign-off commit command only after the interface and runtime eligibility reviews are complete and the tests pass. The user creates the signed-off commit with the `Speedrun-Node: <id>` and `Source-Commit: <candidate>` trailers.

## Record the decision

After the user's commit, verify the node trailer, parent, and reachability from `beta-release`. Record the actual beta commit and clear the active review together. Preserve the approved commits for beta rebuilds and replay them in queue order as documented. Stage the next node only after the previous review finishes. For a rejected or empty review, keep the record and get the user's direction before clearing any staged changes.
