#!/usr/bin/env python3
"""Create run records and verify or render the performance leaderboards."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "leaderboard/samp-tiny-b300"
REPORTS = ROOT / "report/runs"
README = ROOT / "README.md"
LEADERBOARD_START = "<!-- BEGIN LEADERBOARD -->"
LEADERBOARD_END = "<!-- END LEADERBOARD -->"
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
REVISION = re.compile(r"[0-9a-f]{40}")
STATES = {"planned", "blocked", "failed", "no_gain", "qualified"}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def evidence_file(base, relative):
    declared = Path(relative)
    path = (base / declared).resolve()
    require(not declared.is_absolute() and path.is_relative_to(base),
            f"invalid evidence path {relative}")
    require(path.is_file(), f"missing evidence file {relative}")
    return path


def verify_history():
    board = read(HISTORY / "leaderboard.json")
    commits = read(HISTORY / "commits.json")
    figure = evidence_file(HISTORY, "evidence/figure-20261120/throughput-progress-data.json")
    source = read(figure)
    evidence_file(figure.parent, "slurm-timestamps.json")
    records = []
    other = []
    high = 0.0
    for row in source["rows"]:
        name = f'{row["job"]}-{Path(row["source"]).name}'
        decision = read(evidence_file(HISTORY, f"evidence/{name}"))
        timing = decision
        for key in re.findall(r"[^.\[\]]+", row["timing_field"]):
            timing = timing[int(key)] if isinstance(timing, list) else timing[key]
        throughput = source["tokens_per_update"] / timing
        require(math.isclose(timing, row["seconds_per_update"], rel_tol=1e-14)
                and math.isclose(throughput, row["tokens_per_second"], rel_tol=1e-14),
                f'job {row["job"]}: timing or throughput mismatch')
        recorded = row["tokens_per_second"]
        (records if recorded > high else other).append(row)
        high = max(high, recorded)
        require(high == row["running_max_tokens_per_second"], f'job {row["job"]}: wrong envelope')
    require(board["points"] == len(source["rows"]), "historical point count mismatch")
    require(len(board["not_record_highs"]) == len(other)
            and len(board["record_highs"]) == len(records),
            "historical observations differ from the frozen figure")
    for row, saved in zip(other, board["not_record_highs"]):
        require(same_observation(row, saved), f'job {row["job"]}: omitted observation differs')
        require(nonempty(saved.get("stage_en")), f'job {row["job"]}: missing English stage label')
    for index, (row, record) in enumerate(zip(records, board["record_highs"])):
        require(same_observation(row, record),
                f'job {row["job"]}: leaderboard evidence differs')
        require(record["leaderboard_id"] == f"LB-{index:03d}" and
                record["implementation_commit"] == commits.get(str(row["job"])),
                f'job {row["job"]}: historical ID or implementation mapping differs')
    require(len(commits) == len(records) - 1, "historical commit count mismatch")
    return board


def same_observation(original, saved):
    return all(saved[key] == value for key, value in original.items() if key != "source_sha256")


def verify_component_archive():
    archive = ROOT / "report/history/initial-absmax-dac"
    component = ROOT / "benchmarks/initial_absmax_dac"
    migration = read(archive / "MIGRATION.json")
    for destination in migration["source_path_map"].values():
        relocated = destination.removeprefix("benchmarks/runtime_performance/initial_absmax_dac/")
        evidence_file(component, relocated)
    for destination in migration["evidence_path_map"].values():
        evidence_file(archive, Path(destination).name)


def load_protocols():
    protocols = {}
    for path in sorted((ROOT / "protocols").glob("*.json")):
        protocol = read(path)
        identifier = protocol["id"]
        require(identifier == path.stem and SLUG.fullmatch(identifier),
                f"{path.name}: protocol ID must match its filename")
        for field in ("benchmark", "scope", "workload", "measurement"):
            require(nonempty(protocol[field]), f"{identifier}: missing {field}")
        benchmark = (ROOT / protocol["benchmark"]).resolve()
        require(benchmark.is_relative_to(ROOT / "benchmarks") and benchmark.is_file(),
                f"{identifier}: missing benchmark entry point")
        metric = protocol["metric"]
        require(nonempty(metric["unit"]) and metric["direction"] in {"lower", "higher"},
                f"{identifier}: invalid metric")
        checks = protocol["required_checks"]
        require(isinstance(checks, list) and checks and all(map(nonempty, checks))
                and len(checks) == len(set(checks)), f"{identifier}: invalid required checks")
        require(type(protocol["min_pairs"]) is int and protocol["min_pairs"] >= 2,
                f"{identifier}: at least two pairs are required")
        require(positive(protocol["min_gain_percent"]), f"{identifier}: invalid gain floor")
        protocols[identifier] = protocol
    return protocols


def qualified_metrics(run, protocol):
    identifier = run["id"]
    for arm in ("reference", "candidate"):
        source = run[arm]
        require(REVISION.fullmatch(source["revision"]) and nonempty(source["build"])
                and nonempty(source["command"]), f"{identifier}: incomplete {arm} provenance")
    require(nonempty(run["environment"]), f"{identifier}: missing execution environment")
    checks = run["checks"]
    for check in protocol["required_checks"]:
        require(checks.get(check) == "pass", f"{identifier}: {check} must pass")
    evidence = run["evidence"]
    require(isinstance(evidence, list) and evidence, f"{identifier}: missing evidence files")
    pairs = run["pairs"]
    require(len(pairs) >= protocol["min_pairs"], f"{identifier}: not enough matched pairs")
    require({pair["order"] for pair in pairs} == {"reference-first", "candidate-first"},
            f"{identifier}: both arm orders must be represented")
    for pair in pairs:
        require(positive(pair["reference"]) and positive(pair["candidate"]),
                f"{identifier}: invalid sample")
    lower = protocol["metric"]["direction"] == "lower"
    gains = [
        100 * ((1 - p["candidate"] / p["reference"]) if lower
               else (p["candidate"] / p["reference"] - 1))
        for p in pairs
    ]
    gain = median(gains)
    require(math.isfinite(gain) and gain >= protocol["min_gain_percent"],
            f"{identifier}: matched median gain {gain:.3f}% is below the protocol floor")
    return median(p["reference"] for p in pairs), median(p["candidate"] for p in pairs), gain


def load_runs(protocols):
    runs = []
    groups = defaultdict(list)
    for path in sorted(REPORTS.glob("*/run.json")):
        run = read(path)
        identifier = run["id"]
        require(identifier == path.parent.name and SLUG.fullmatch(identifier),
                f"{path}: run ID must match its directory")
        require(run["status"] in STATES and nonempty(run["hypothesis"]), f"{identifier}: invalid run")
        require(run["status"] == "planned" or nonempty(run.get("outcome")),
                f"{identifier}: record the outcome")
        protocol = protocols[run["protocol"]]
        for artifact in run["evidence"]:
            evidence_file(ROOT, artifact["path"])
        runs.append(run)
        if run["status"] == "qualified":
            baseline, candidate, gain = qualified_metrics(run, protocol)
            reference = run["reference"]
            cohort = (protocol["id"], run["environment"], reference["revision"],
                      reference["build"], reference["command"])
            groups[cohort].append((identifier, baseline, candidate, gain, len(run["pairs"])))
    return runs, groups


def render_history(history):
    records = history["record_highs"]
    other = history["not_record_highs"]
    audit = read(ROOT / "report/history/samp-source-recovery/final-audit.json")
    confirmatory_job = audit["canonical_confirmatory_job"]
    confirmation = next((row for row in other if row["job"] == confirmatory_job), None)
    require(confirmation is not None, f"historical confirmation job {confirmatory_job} is missing")
    peak = records[-1]
    lines = [
        "### Historical SAMP Tiny on B300",
        "",
        "Tiny Llama 17M on one NVIDIA B300, FP32/math, microbatch 80, six accumulation steps, "
        "and context length 1,024. Throughput is measured over complete training updates "
        "(491,520 tokens per update). Row-to-row increases describe the historical observations.",
        "",
        f"Highest displayed result **{peak['tokens_per_second']:,.2f} tokens/s** (job {peak['job']}). "
        f"Prespecified confirmation **{confirmation['tokens_per_second']:,.2f} tokens/s** "
        f"(job {confirmatory_job}).",
        "",
        "| ID | Completed (New York) | Job | Technique | tokens/s | Increase over displayed high | Implementation commit |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    previous = None
    for row in records:
        identifier = row["leaderboard_id"]
        note = evidence_file(HISTORY, f"records/{identifier}-{row['technique']}.md").relative_to(ROOT)
        throughput = row["tokens_per_second"]
        increase = "baseline" if previous is None else f"{100 * (throughput / previous - 1):+.3f}%"
        commit = row["implementation_commit"]
        implementation = "`baseline`"
        if commit:
            implementation = (
                f"[`{commit[:12]}`](https://github.com/Zhaoxian-Wu/aihwkit/commit/{commit})"
            )
        lines.append(
            f"| [{identifier}]({note.as_posix()}) | {row['completed_time']} | {row['job']} | "
            f"{row['title']} | {throughput:,.2f} | {increase} | {implementation} |"
        )
        previous = throughput
    lines += [
        "",
        "<details>",
        "<summary>Other displayed historical observations</summary>",
        "",
        "| Job | Stage | tokens/s |",
        "|---:|---|---:|",
    ]
    lines += [f"| {row['job']} | {row['stage_en']} | {row['tokens_per_second']:,.2f} |" for row in other]
    lines += [
        "",
        "</details>",
        "",
        "[Measurement protocol and original evidence](leaderboard/samp-tiny-b300/)",
    ]
    return lines


def render_qualified(protocols, groups):
    lines = [
        "### Qualified comparisons",
        "",
        "Generated from run records. Rank by candidate median within each matched cohort.",
        "The gain column is the median of the paired percentage gains.",
        "",
    ]
    if not groups:
        lines += ["No new run has qualified.", ""]
    for (identifier, environment, revision, build, _), rows in sorted(groups.items()):
        metric = protocols[identifier]["metric"]
        direction = 1 if metric["direction"] == "lower" else -1
        lines += [
            f"#### {identifier}",
            "",
            f"Environment: {environment}  ",
            f"Reference revision: `{revision}`  ",
            f"Reference build: {build}",
            "",
            f"[Reference command](report/runs/{rows[0][0]}/run.json)",
            "",
            f"| Run | Reference ({metric['unit']}) | Candidate ({metric['unit']}) | Paired gain | Pairs |",
            "|---|---:|---:|---:|---:|",
        ]
        for run_id, baseline, candidate, gain, count in sorted(rows, key=lambda row: (direction * row[2], row[0])):
            lines.append(f"| [{run_id}](report/runs/{run_id}/run.json) | {baseline:.6g} | "
                         f"{candidate:.6g} | {gain:+.2f}% | {count} |")
        lines.append("")
    return lines


def render_readme(text, history, protocols, groups):
    require(text.count(LEADERBOARD_START) == text.count(LEADERBOARD_END) == 1,
            "README.md needs exactly one pair of leaderboard markers")
    before, separator, section = text.partition(LEADERBOARD_START)
    _, closing, after = section.partition(LEADERBOARD_END)
    require(closing, "README.md leaderboard markers are out of order")
    lines = render_history(history) + [""] + render_qualified(protocols, groups)
    content = "\n".join(lines).rstrip("\n")
    return f"{before}{separator}\n\n{content}\n\n{closing}{after}"


def new_run(identifier, protocol_id, hypothesis, protocols):
    require(SLUG.fullmatch(identifier), "run ID must use lowercase words separated by hyphens")
    require(nonempty(hypothesis), "describe a measurable hypothesis")
    require(protocol_id in protocols, f"unknown protocol {protocol_id}")
    directory = REPORTS / identifier
    directory.mkdir(exist_ok=False)
    draft = {
        "id": identifier, "protocol": protocol_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "planned", "hypothesis": hypothesis, "outcome": "",
        "environment": "", "reference": {}, "candidate": {}, "checks": {},
        "pairs": [], "evidence": [],
    }
    path = directory / "run.json"
    path.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="validate evidence and verify the generated board is current")
    commands.add_parser("render", help="regenerate the leaderboard section in README.md")
    draft = commands.add_parser("new-run", help="create a new draft without replacing an existing run")
    draft.add_argument("id")
    draft.add_argument("--protocol", required=True)
    draft.add_argument("--hypothesis", required=True)
    args = parser.parse_args()
    try:
        protocols = load_protocols()
        if args.command == "new-run":
            new_run(args.id, args.protocol, args.hypothesis, protocols)
            return
        history = verify_history()
        verify_component_archive()
        runs, groups = load_runs(protocols)
        current = README.read_text(encoding="utf-8")
        output = render_readme(current, history, protocols, groups)
        if args.command == "render":
            if current != output:
                README.write_text(output, encoding="utf-8")
        else:
            require(current == output,
                    "README.md leaderboard is stale; run python3 scripts/research.py render")
        highs = len(history["record_highs"]) - 1
        print(f"Verified {history['points']} historical observations ({highs} strict highs), "
              f"{len(protocols)} protocols and {len(runs)} prospective runs.")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"research: {error}\n")


if __name__ == "__main__":
    main()
