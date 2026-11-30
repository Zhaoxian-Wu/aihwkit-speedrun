---
name: runtime-performance
description: Profile and optimize AIHWKit simulator or CUDA runtime paths while preserving physical device, numerical, RNG, and caller semantics. Use for native AIHWKit performance experiments and integration.
---

# AIHWKit runtime performance

Use Git revisions, versioned protocol IDs, and artifact paths for provenance. Skip checksum generation and validation by default. If an additional hash check seems necessary, explain why and obtain the user's approval before adding it.

From the research root, use the local `aihwkit/` link to reach the primary checkout. Read its current AGENTS.md, status, and benchmark dependencies. Use `aihwkit/.worktrees/auto-evolve` for edits, staging, builds, and tests on `auto-evolve`. Load that worktree's extension when testing its candidate. Use the primary checkout for beta review. Preserve unrelated staged and unstaged work.

## Device-agnostic optimization

- Design the optimized path to work across the devices supported by its backend. Base runtime eligibility on requirements of the implementation, such as available operations, precision, math mode, layout, and resource limits. Keep GPU models, exact compute capabilities, and exact CUDA or cuBLAS versions used during experiments in the validation evidence. Remove allowlists that simply mirror the tested GPU and library combination. Document the concrete dependency behind any minimum capability, minimum version, or narrowly scoped compatibility check.
- Preserve the numerical contract across eligible devices. If the optimization relies on an undocumented library choice, such as a particular GEMM accumulation order, redesign it around behavior that holds across supported devices. Keep the existing path for inputs or environments that lack a required capability or cannot preserve the contract.
- Record the GPU and runtime versions that exercised the optimized path and the fallback. When additional hardware or runtime versions are available, exercise the optimized path on a second compatible configuration. Scope correctness and speed claims to the configurations and paths actually tested.

## Shared baseline build

- For prospective Speedrun comparisons, pin one unchanged AIHWKit commit that supports the intended workloads. At first use, check it out detached in `aihwkit/.worktrees/speedrun-baseline` and build a standalone AIHWKit package with its own native extension. Use the same baseline revision across runs and reuse the same package for a matching build environment. Keep the worktree pinned and its source clean. Store the package outside versioned evidence in a versioned path or artifact store. Record the full commit, worktree, package location, build command, and toolchain in `report/baseline.md` so later runs can reuse it.
- Build the candidate separately. Launch each arm in a fresh process with an explicit package import path and verify the resolved paths of both `aihwkit` and `aihwkit.simulator.rpu_base` before measuring. Record the actual loaded builds and commands in the [run record](../../../docs/run-records.md). Match workload, inputs, settings, and device/runtime. A configuration-only protocol that specifies one common build uses the baseline package for both configurations.
- Keep experimental A/B switches in the benchmark harness. For an implementation change, select the two arms by package and run the candidate through its normal public API. Keep the candidate's eligibility checks and fallbacks for correctness and device compatibility. Remove experiment-only parameters, bindings, and guards before beta review.
- If a different toolchain or CUDA target requires another package, build it from the same pinned source and record it as a distinct artifact. Update the shared baseline revision explicitly and retain the prior build references and samples. Use the actual reference build to group results and preserve the frozen historical SAMP comparisons.

## Validate the runtime change

- Profile a representative native workload and locate the bottleneck. Account for overlapping CPU, transfer, and CUDA work and avoid charging a nested duration twice.
- Preserve numerical behavior, physical tile state, gradients, RNG consumption, retries, ownership and save/restore behavior as applicable. The [analog training reference](references/analog-training.md) lists the SAMP and AIHWKit checks that matter when selecting a qualification workload.
- Use a scoped prototype to test the hypothesis, then measure the normal integrated call path before attributing a gain to the implementation. Preserve native fallback and admission checks. Record the Git revision and actual loaded build path in evidence and leave runtime dispatch to its normal correctness and compatibility checks.
- Compare the actual reference and candidate builds under the same workload and device/runtime. Track setup and cleanup, peak memory, and any evaluation or checkpoint boundaries. Keep kernel, operation, complete-update, and training-wall results at their measured scope.
- Record the result in this research repository. AIHWKit code, correctness tests, and maintained implementation documentation belong to one coherent change in AIHWKit. Apply its local build, real-GPU validation, and commit instructions.

## Pre-commit interface review

After implementation, make a separate pass over the full proposed diff. Use `git diff --cached` for a staged patch. Inventory the interfaces introduced or expanded by this change, including public APIs and configuration fields, Python/C++ bindings, and internal types, wrappers, or helpers that introduce a new contract between callers and implementation.

For each interface, trace its actual callers and identify the contract it serves. Check whether the existing API or a direct implementation at the call site preserves behavior with less indirection. Remove unnecessary interfaces and collapse layers that only forward calls or anticipate future reuse. Keep abstractions that serve a concrete need such as caller compatibility, shared invariants, or ownership. Apply the same check to interfaces already exercised by tests.

In the handoff, summarize what was removed and why any surviving new interface is needed. After simplifying, review the resulting diff and rerun the checks affected by the edits before commit handoff, including matched performance measurements if the measured path changed.
