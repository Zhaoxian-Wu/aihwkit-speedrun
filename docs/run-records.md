# Run records

Create a draft with `python3 scripts/research.py new-run <id> --protocol <protocol-id> --hypothesis '<measurable hypothesis>'`. Use a unique lowercase ID. Add logs and analysis under `report/runs/<id>/` beside the generated `run.json`. Use the same ID when continuing the same experiment. Give an independent candidate or a protocol change its own run.

## Protocols

A file in [protocols/](../protocols/) fixes the workload, timed boundary, metric unit and direction, minimum matched pairs, minimum worthwhile gain, and required checks. A run records the versioned protocol ID. Use a new protocol ID when one of those choices changes. If the same recipe runs on different environments, include the exact environment on each record so the generated board can distinguish them.

## Completing a record

- Set `status` to `blocked`, `failed`, `no_gain`, or `qualified` and summarize the result in `outcome`. Retain partial observations and first failures. Only `qualified` is eligible for the generated board.
- For each arm fill `reference` and `candidate` with the full implementation Git `revision`, `build` identifying the loaded artifact, such as a CI artifact URL or a versioned build path, and exact `command`. In `environment` record the hardware, software stack, and relevant runtime settings. Use a stable single-line description across genuinely matched runs.
- In `checks`, use each protocol's named check as a key. A qualified result requires every value to be `"pass"` and an evidence file showing what ran. For an RNG or numerical change, write down the actual equivalence criterion and limits.
- In `pairs`, use objects with `reference`, `candidate`, and `order`. Both values are positive scalars in the protocol's unit. Order is `reference-first` or `candidate-first`. Preserve the original order and every sample prescribed by the protocol in the linked logs.
- In `evidence`, use objects with a repository-relative `path`, such as a compact raw output or validation receipt. Large or restricted artifacts can remain external. A checked-in receipt should identify their versioned URI and access prerequisites.
- Record memory, setup, cleanup, evaluation, and checkpoint effects in the run notes when relevant. Timing one operation supports a claim at that operation's scope.

`python3 scripts/research.py render` regenerates [the leaderboard in the README](../README.md#performance-leaderboard). Rank candidate medians only within the same protocol, environment, and exact reference build/command. The qualification threshold applies to the median of **paired percentage improvements**. For lower-is-better metrics the improvement is `100 × (1 − candidate / reference)`. For higher-is-better metrics it is `100 × (candidate / reference − 1)`.

`python3 scripts/research.py check` checks that evidence files exist, validates the historical timing values and prospective run records, and confirms that the generated leaderboard is current. Research review still needs to establish whether the experiment actually met its declared workload, correctness checks, and resource budget.
