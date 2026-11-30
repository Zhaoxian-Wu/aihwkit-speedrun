# AIHWKit runtime performance

Read the owning repository's current AGENTS.md first. General simulator features belong in the AIHWKit repository; OWT/FineWeb, Llama and SAMP are example validation workloads. Apply a study's experiment/training guides only when running that study; they own its run identities, hardware choices, holds and authorization.

## Semantics that affect a valid speed claim

Keep the selected model/data/context/global-batch, precision/attention, optimizer and LR clock, evaluation windows, and training budget. Changes to these are a scientific comparison, not automatically a semantics-preserving optimization.

For physical reads and updates retain DAC/ADC, noise, bound management, mapping, finite-pulse/device state, native embedding/head paths, gradients, RNG allocation/draw order, and fallback behavior. Check the actual caller and device state, not only Python settings or apparent tensor equality. For a strictly bitwise claim retain the relevant arithmetic/reduction order, including supported NaN/Inf/signed-zero/subnormal behavior; otherwise state the narrower verified domain or equivalence claim.

The SAMP initial-absmax/DAC study is a concrete example: identical input pointers and unchanged absmax do not prove unchanged input contents between public init/apply calls. Early DAC needs a trusted native caller frame and explicit owner/input/IO/buffer/scales/flags/stream identity. Keep original random-state allocation and all retries. A standalone component result does not qualify native integration.

## Evidence and resource planning

- Reuse source-matched completed native/shape tests; qualify new code/shape/lifecycle differences rather than repeatedly replaying old gates.
- Keep component timing separate from full G480 update, fixed evaluation, restore, and cleanup. The original SAMP comparison has explicit matched gates and canonical-repeat rules; read and preserve its actual protocol rather than copying a convenient partial result.
- Plan both aggregate host RAM and per-GPU VRAM, including two-rank initialization and state copies. Slurm cgroup `oom_kill` concerns host allocation. An NCCL error or absurd broadcast allocation after another rank fails can be secondary; localize the first traceback before selecting a fix.
- Record primitive-reference differences such as explicit CUDA memset/copy versus the real native caller's reset/BLAS copy. Preserve all samples and resource failures; no partial-run splicing or fastest-repeat selection.
- Use frozen source/private candidates and record the paths of the loaded libraries. Leave the shared release and unrelated worktrees untouched. Effective RPU CUDA target rules can override generic CMake architecture values; verify generated rules and the library's actual architecture.
- Cluster login nodes are for permitted lightweight administration. Put substantial compilation or CPU/GPU testing in an allocated compute job, following the site's rules. Observe existing jobs/holds; do not cancel or reroute unrelated work.

For the optional sibling analog-transformer study, its `code/scalable-analog-training/docs/owt-training.md`, inventory, `GUIDES/experiments.md`, and `GUIDES/owt-batch-vram-planning.md` govern its experiments. Read its Delta workflow only for Delta actions. These are external study dependencies, not prerequisites for generic AIHWKit performance work. Existing user approval persists within its scope; never infer new publishing, messaging, or production permissions from this skill.
