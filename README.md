# AIHWKit Speedrun

A research repository for improving runtime and training efficiency. It tracks SAMP training throughput, benchmark protocols, and the evidence behind each optimization. Optimized implementation code lives in its owning project, initially AIHWKit.

| Path | Contents |
|---|---|
| [benchmarks/](benchmarks/) | CUDA pulse update, Tiny tile execution, and archived AbsMax/DAC component drivers |
| [protocols/](protocols/) | Versioned workloads, measurement boundaries, and qualification rules |
| [report/](report/) | Experiment records, selected historical logs, and evidence |
| [leaderboard/](leaderboard/) | SAMP measurement protocol, historical records, and source evidence |
| [.agents/skills/](.agents/skills/) | Workflows for iteration, maintenance, and AIHWKit-specific profiling |
| [docs/](docs/) | Run record format and migration provenance |

## Performance leaderboard

<!-- BEGIN LEADERBOARD -->

### Historical SAMP Tiny on B300

Tiny Llama 17M on one NVIDIA B300, FP32/math, microbatch 80, six accumulation steps, and context length 1,024. Throughput is measured over complete training updates (491,520 tokens per update). Row-to-row increases describe the historical observations.

Highest displayed result **304,083.65 tokens/s** (job 169853). Prespecified confirmation **288,969.41 tokens/s** (job 169878).

| ID | Completed (New York) | Job | Technique | tokens/s | Increase over displayed high | Implementation commit |
|---|---|---:|---|---:|---:|---|
| [LB-000](leaderboard/samp-tiny-b300/records/LB-000-baseline.md) | 2026-10-31T18:18:05-04:00 | 109602 | Original displayed baseline | 54,035.98 | baseline | `baseline` |
| [LB-001](leaderboard/samp-tiny-b300/records/LB-001-row-result-reuse.md) | 2026-11-02T20:18:19-05:00 | 117979 | Reuse unchanged embedding/head row results | 117,530.46 | +117.504% | [`fdac4e281f3b`](https://github.com/Zhaoxian-Wu/aihwkit/commit/fdac4e281f3b256635af295407f57ed6bbfb02ba) |
| [LB-002](leaderboard/samp-tiny-b300/records/LB-002-bm-retry-reuse.md) | 2026-11-03T13:28:11-05:00 | 120788 | Reuse bound-management retry work | 142,328.53 | +21.099% | [`1d57d4b9af88`](https://github.com/Zhaoxian-Wu/aihwkit/commit/1d57d4b9af885b52eb51fe01a5a52265bf0a67a2) |
| [LB-003](leaderboard/samp-tiny-b300/records/LB-003-bm-first-round.md) | 2026-11-03T13:54:07-05:00 | 120888 | Reuse first-round BM preparation | 146,639.86 | +3.029% | [`e8374dbae73d`](https://github.com/Zhaoxian-Wu/aihwkit/commit/e8374dbae73da53830dd7b033d3feea00493424b) |
| [LB-004](leaderboard/samp-tiny-b300/records/LB-004-bm-classification-cache.md) | 2026-11-03T15:12:58-05:00 | 121291 | Cache BM row classification | 183,605.97 | +25.209% | [`a249d063f9ad`](https://github.com/Zhaoxian-Wu/aihwkit/commit/a249d063f9ada08e5fded6e812e51da7bc59867c) |
| [LB-005](leaderboard/samp-tiny-b300/records/LB-005-fused-nll.md) | 2026-11-03T15:47:06-05:00 | 121426 | Fuse negative-log-likelihood processing | 197,696.64 | +7.674% | [`1f9f0cdba609`](https://github.com/Zhaoxian-Wu/aihwkit/commit/1f9f0cdba6098adc0af6efb151abf3c36cca51c1) |
| [LB-006](leaderboard/samp-tiny-b300/records/LB-006-loss-row-statistics.md) | 2026-11-09T11:25:56-05:00 | 129266 | Fuse loss row statistics | 199,633.58 | +0.980% | [`cdf5bbb1ce9a`](https://github.com/Zhaoxian-Wu/aihwkit/commit/cdf5bbb1ce9a604eecbe253d7c66156d023c1d39) |
| [LB-007](leaderboard/samp-tiny-b300/records/LB-007-autograd-thread-rows.md) | 2026-11-10T01:26:43-05:00 | 139569 | Scope row metadata to the autograd thread | 202,250.56 | +1.311% | [`99c1b3a5d8c7`](https://github.com/Zhaoxian-Wu/aihwkit/commit/99c1b3a5d8c782fbb27b2395abe2847345e0e38c) |
| [LB-008](leaderboard/samp-tiny-b300/records/LB-008-bm-loss-composition.md) | 2026-11-12T12:19:22-05:00 | 149264 | Compose BM with row-statistics loss | 210,323.61 | +3.992% | [`a5aafc7d1dbf`](https://github.com/Zhaoxian-Wu/aihwkit/commit/a5aafc7d1dbf633f515ed1f9f8316df95f41682e) |
| [LB-009](leaderboard/samp-tiny-b300/records/LB-009-parallel-adc.md) | 2026-11-15T18:02:09-05:00 | 159067 | Parallelize the final ADC path | 251,038.00 | +19.358% | [`d291a82e3e10`](https://github.com/Zhaoxian-Wu/aihwkit/commit/d291a82e3e1092ece6029195f6c57276e299bd7d) |
| [LB-010](leaderboard/samp-tiny-b300/records/LB-010-adc-branch-selection.md) | 2026-11-15T23:48:45-05:00 | 159874 | Optimize ADC branch selection | 252,571.99 | +0.611% | [`8c7e7276aef5`](https://github.com/Zhaoxian-Wu/aihwkit/commit/8c7e7276aef566ab53232ab174842cf450aa9d53) |
| [LB-011](leaderboard/samp-tiny-b300/records/LB-011-adc-owner-partitions.md) | 2026-11-16T01:32:18-05:00 | 160123 | Partition ADC RNG owners | 264,295.94 | +4.642% | [`54b136953436`](https://github.com/Zhaoxian-Wu/aihwkit/commit/54b1369534366e189f41883b8405cddee39cb64a) |
| [LB-012](leaderboard/samp-tiny-b300/records/LB-012-dac-event-pool.md) | 2026-11-16T12:16:40-05:00 | 160979 | Pool DAC buffers with CUDA events | 274,384.23 | +3.817% | [`8b9544788d5d`](https://github.com/Zhaoxian-Wu/aihwkit/commit/8b9544788d5d78c000b9807085c13f667281d991) |
| [LB-013](leaderboard/samp-tiny-b300/records/LB-013-adc-mapping-cache.md) | 2026-11-16T19:19:32-05:00 | 162259 | Cache ADC mapping scalars | 277,616.06 | +1.178% | [`3a244620f821`](https://github.com/Zhaoxian-Wu/aihwkit/commit/3a244620f8217b4d0f1a480d3623ec308009f913) |
| [LB-014](leaderboard/samp-tiny-b300/records/LB-014-adc-trig-reuse.md) | 2026-11-16T19:45:02-05:00 | 162350 | Reuse Gaussian-noise trigonometric results | 278,120.26 | +0.182% | [`88326b1f222d`](https://github.com/Zhaoxian-Wu/aihwkit/commit/88326b1f222d6083ee9fa414cb9333e470880ff1) |
| [LB-015](leaderboard/samp-tiny-b300/records/LB-015-dac-ordered-compaction.md) | 2026-11-17T03:31:06-05:00 | 163694 | Compact DAC work in original order | 284,759.87 | +2.387% | [`5c1d38e29493`](https://github.com/Zhaoxian-Wu/aihwkit/commit/5c1d38e29493bfe0f2fc2783ea2c364f46dbe785) |
| [LB-016](leaderboard/samp-tiny-b300/records/LB-016-dac-warp-row-layout.md) | 2026-11-17T05:23:59-05:00 | 163926 | Use a warp-row DAC compaction layout | 289,168.42 | +1.548% | [`028f28f48ca6`](https://github.com/Zhaoxian-Wu/aihwkit/commit/028f28f48ca6c097e13cb30805d1f1b72d7a3268) |
| [LB-017](leaderboard/samp-tiny-b300/records/LB-017-weight-load-locality.md) | 2026-11-17T07:29:30-05:00 | 164195 | Improve weight-load locality | 298,365.73 | +3.181% | [`843cad566dc7`](https://github.com/Zhaoxian-Wu/aihwkit/commit/843cad566dc7345ef68716314d612cdc7589dff2) |
| [LB-018](leaderboard/samp-tiny-b300/records/LB-018-cpu-performance-policy.md) | 2026-11-17T11:11:25-05:00 | 164862 | Request the CPU performance policy | 302,049.43 | +1.235% | [`d0163236fd87`](https://github.com/Zhaoxian-Wu/aihwkit/commit/d0163236fd878fe7b35be58af416a7db03e0344e) |
| [LB-019](leaderboard/samp-tiny-b300/records/LB-019-adjacent-classification.md) | 2026-11-19T12:26:04-05:00 | 169853 | Scan adjacent elements for classification | 304,083.65 | +0.673% | [`db991b16330d`](https://github.com/Zhaoxian-Wu/aihwkit/commit/db991b16330d8c817dde9a20ff223de91b13eed5) |

<details>
<summary>Other displayed historical observations</summary>

| Job | Stage | tokens/s |
|---:|---|---:|
| 123351 | Sparse row path | 192,127.00 |
| 161128 | Eight-partition ADC | 270,880.04 |
| 164452 | PTX ordered scan (confirmation run) | 282,862.07 |
| 164973 | Fixed CPU performance governor (round 2) | 301,438.34 |
| 169878 | Adjacent-element classification scan (round 2) | 288,969.41 |

</details>

[Measurement protocol and original evidence](leaderboard/samp-tiny-b300/)

### Qualified comparisons

Generated from run records. Rank by candidate median within each matched cohort.
The gain column is the median of the paired percentage gains.

No new run has qualified.

<!-- END LEADERBOARD -->

## Check evidence and build the site offline

From the repository root, use Python 3.9 or newer:

```bash
python3 scripts/research.py check
python3 website/build.py
```

Both commands use only the Python standard library, as documented in
[requirements.txt](requirements.txt). They run without an AIHWKit checkout,
`load_env.sh`, or CUDA. The site build writes to `website/dist/`.

## Connect the AIHWKit checkout

Start the agent from this research repository so it can load its skills and find
experiment records. The local `aihwkit/` symlink leads to your primary AIHWKit
checkout for human review. Benchmark protocols, logs, and leaderboard
updates belong in this repository.

For a fresh clone next to an existing AIHWKit checkout, create the link once:

```bash
ln -s ../aihwkit aihwkit
git -C aihwkit status --short --branch
```

Use the actual path to your primary checkout if it lives elsewhere. Read
`aihwkit/AGENTS.md` before editing in either checkout.

## Start an iteration

Run agent-driven iterations on `auto-evolve` in
`aihwkit/.worktrees/auto-evolve`. Build and test with that worktree's own
extension. Use `beta-release` in the primary `aihwkit/` checkout for human
review and staging. Each checkout has its own index, so the two can proceed
in parallel for independent nodes.

If the dedicated worktree is missing on another machine, create it once:

```bash
git -C aihwkit worktree add .worktrees/auto-evolve auto-evolve
```

For AIHWKit Python or build commands, enter the iteration worktree first and
source the primary checkout's `load_env.sh` from the `aihwkit-cuda-dev`
environment.

Copy this prompt from the research root:

> Use `$evolve-performance` on `auto-evolve`.

State the compute budget if GPU benchmarking is in scope. See the
[protocols](protocols/) and [run records](docs/run-records.md).

## Beta review

Run `python3 scripts/beta_review.py` or ask the agent for the next step.
The [review skill](.agents/skills/review-beta-node/SKILL.md) stages one candidate
on `beta-release` for your review. The [queue](docs/beta-review.md) tracks accepted
patches across beta rebuilds.

Run `python3 scripts/research.py check` to verify evidence and the homepage
leaderboard locally. GitHub Actions runs the same offline check on pull requests
and pushes.
