#!/usr/bin/env python3
"""Report the next AIHWKit beta review without changing Git or the queue."""

import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BETA = "refs/heads/beta-release"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_queue():
    history = read(ROOT / "leaderboard/samp-tiny-b300/leaderboard.json")
    ledger = read(ROOT / "report/beta-review.json")
    nodes = {
        row["leaderboard_id"]: {"source": row["implementation_commit"]}
        for row in history["record_highs"] if row["implementation_commit"]
    }
    for identifier, entry in ledger["nodes"].items():
        nodes.setdefault(identifier, {}).update(entry)
    preceding = set()
    for identifier, entry in nodes.items():
        dependencies = entry.get("depends_on", [])
        if not isinstance(dependencies, list) or any(node not in preceding for node in dependencies):
            raise ValueError(f"{identifier}: depends_on must list earlier nodes")
        preceding.add(identifier)
        for field in ("source", "candidate", "beta_commit"):
            if field in entry or field == "source":
                if not re.fullmatch(r"[0-9a-f]{40}", entry[field]):
                    raise ValueError(f"{identifier}: {field} must be a full Git commit ID")
    active = ledger["active"]
    if active is not None:
        if active["node"] not in nodes or not re.fullmatch(r"[0-9a-f]{40}", active["beta_base"]):
            raise ValueError("active must identify a queue node and its beta base commit")
        if not nodes[active["node"]].get("candidate"):
            raise ValueError("active node has no candidate commit")
    return nodes, active


def git(checkout, *args):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(checkout), *args],
                          text=True, capture_output=True)


def output(checkout, *args):
    result = git(checkout, *args)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def report(checkout):
    nodes, active = load_queue()
    beta = output(checkout, "rev-parse", "--verify", BETA)
    branch = output(checkout, "rev-parse", "--abbrev-ref", "HEAD")
    # Preserve the first column of unstaged-only porcelain rows.
    result = git(checkout, "status", "--porcelain=v1", "--untracked-files=no")
    if result.returncode:
        raise ValueError(result.stderr.strip() or "git status failed")
    changes = [row[:2] for row in result.stdout.splitlines()]
    staged = any(row[0] != " " for row in changes)
    unstaged = any(row[1] != " " for row in changes)
    conflicts = bool(output(checkout, "diff", "--name-only", "--diff-filter=U"))
    busy = any((checkout / output(checkout, "rev-parse", "--git-path", marker)).exists()
               for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge",
                              "rebase-apply", "sequencer", "BISECT_LOG"))
    integrated = {
        node for node, entry in nodes.items()
        if entry.get("beta_commit")
        and git(checkout, "merge-base", "--is-ancestor", entry["beta_commit"], beta).returncode == 0
    }
    print(f"Integrated on beta-release: {len(integrated)}/{len(nodes)}")
    print(f"Primary checkout: {branch}; staged: {'yes' if staged else 'no'}; "
          f"unstaged: {'yes' if unstaged else 'no'}; Git operation: {'active' if busy else 'none'}")

    iteration = checkout / ".worktrees/auto-evolve"
    if iteration.is_dir():
        print(f"Auto-evolve worktree: {iteration}")
    next_node = next((node for node in nodes if node not in integrated), None)
    if active is not None:
        node, base = active["node"], active["beta_base"]
        if beta != base:
            parents_and_message = output(checkout, "show", "-s", "--format=%P%n%B", beta)
            parent, _, message = parents_and_message.partition("\n")
            trailers = message.splitlines()
            expected_source = f"Source-Commit: {nodes[node]['candidate']}"
            if (parent == base and f"Speedrun-Node: {node}" in trailers
                    and expected_source in trailers
                    and any(line.startswith("Signed-off-by: ") for line in trailers)):
                status = "signed-off review commit awaiting recording"
                action = "None if the review is complete. The agent records the beta commit."
            else:
                status = "beta moved since staging"
                action = "Identify the reviewed commit or confirm how to reconcile the active review."
        elif branch != "beta-release":
            status = "active review is outside the checked-out beta branch"
            action = "Tell the agent whether to resume the review or preserve other work first."
        elif conflicts or busy:
            status = "conflict or Git operation needs review"
            action = "Review the affected paths and approve the conflict resolution."
        elif staged:
            status = "staged for human review"
            action = "Review or edit Staged Changes, then ask the agent to validate the final patch. Sign off after tests pass."
        elif changes:
            status = "review edits remain unstaged"
            action = "Review the edits and stage the intended changes for validation."
        else:
            status = "active review has no staged patch"
            action = "Ask the agent to resume staging or close the empty review."
    elif next_node is None:
        print("Next user action: none. All registered nodes are on beta-release.")
        return
    else:
        node, entry = next_node, nodes[next_node]
        if entry.get("beta_commit"):
            status = "approved commit needs reconciliation after beta changed"
            action = "Review how to replay the approved patch or identify its replacement on beta."
        elif not entry.get("candidate"):
            status = "native beta candidate still needed"
            action = "None before candidate preparation. The agent can work in the auto-evolve worktree."
        elif changes or busy:
            status = "candidate ready; primary checkout has existing work"
            action = "Tell the agent how to preserve the primary checkout before staging on beta-release."
        else:
            status = "candidate ready for staging"
            action = "Ask the agent to stage this node on beta-release for review."
    print(f"Node: {node} — {status}")
    print(f"Next user action: {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aihwkit", type=Path, default=ROOT / "aihwkit",
                        help="path to the primary AIHWKit checkout")
    args = parser.parse_args()
    try:
        report(args.aihwkit.resolve(strict=True))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"beta review: {error}\n")


if __name__ == "__main__":
    main()
