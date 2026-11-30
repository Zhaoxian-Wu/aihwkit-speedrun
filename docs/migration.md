# Migration and provenance

The initial import copied research materials from the AIHWKit checkout. It kept the source checkout, existing index, and raw originals intact. Production implementations and recovered historical candidate commits remain in AIHWKit.

| Source in AIHWKit | Destination |
|---|---|
| `benchmarks/tile_execution/` and `benchmarks/pulse_update_rng/` | [Benchmark sources](../benchmarks/) |
| `benchmarks/pulse_update_rng/results/{baseline,sanity}.csv` | [Pulse-update evidence](../report/history/pulse-update-rng/) |
| `archive/runtime-absmax-prototype-20261124:benchmarks/runtime_performance/initial_absmax_dac/` | [Archived AbsMax/DAC source](../benchmarks/initial_absmax_dac/) |
| `benchmarks/PERFORMANCE.md`, `benchmarks/runtime_performance/`, and `report/runtime-performance-migration/` | [Component summary, migration metadata, timings, and validation](../report/history/initial-absmax-dac/) |
| `working-space/{leaderboard.*,commits.json,source-plan.json,records,evidence}` | [Historical Tiny SAMP leaderboard](../leaderboard/samp-tiny-b300/) |
| `working-space/validation/` | [Historical audit and binding test reports](../report/history/samp-source-recovery/) |
| `report/2026-11-26-tile-execution/` | [Selected Tiny and Medium measurements, checks and logs](../report/history/tile-execution/) |
| `report/2026-11-24-native-row-reuse/` | [Native AIHWKit row reuse validation](../report/history/native-row-reuse/) |
| `.agents/skills/runtime-performance/` | [Adapted AIHWKit profiling skill](../.agents/skills/runtime-performance/SKILL.md) |

Frozen figure inputs, decision files, source maps, and imported machine logs retain their original bytes and historical provenance fields. Legacy checksum fields in the archived records are historical metadata. Current research checks use the timing values and referenced files. Source paths in these records identify the original workspace or cluster. They are optional provenance and may require access to the original machine, build, or dataset. AIHWKit's `auto-evolve` branch starts from the recovered archive at `db991b16330d8c817dde9a20ff223de91b13eed5`.

The import focused on efficiency evidence and runnable drivers. ChoppedTransfer bug-fix material, local recovery scripts that modify the old checkout, historical staged diffs, datasets, checkpoints, compiled binaries, and bulk cluster output remain at the source. The local verifier replaces the old board rebuild's dependency on a sibling checkout. The AIHWKit license notice is retained with migrated source. Review the provenance fields and rights to any research artifacts before making the repository public.
