# Tiny tile execution benchmark

`benchmark_tiny.py` compares unpartitioned Tiny with 128-wide physical tiles on one CUDA GPU. Both arms use the active AIHWKit installation, per-vector bound management in both directions, and the same frozen SAMP trainer. The run uses a microbatch of 40, 12 accumulation steps, and a context length of 1024.

```bash
python benchmarks/tile_execution/benchmark_tiny.py \
  --gpu 0 \
  --dataset "$owt_dataset" \
  --trainer "$frozen_trainer" \
  --registration-patch "$bulk_registration_patch" \
  --unpartitioned-snapshot "$unpartitioned_snapshot" \
  --partitioned-snapshot "$partitioned_snapshot" \
  --output "$benchmark_output"
```

Both snapshots should come from the same logical model and physical initialization. The benchmark verifies all 417 slices, the data generator states, the prefetched batch, and the physical updates. It records seven stable samples per arm in each of three pairs by default. Whole-run time also includes launch, evaluation, and checkpoint writes.

The standard SAMP tiled path in `study/train.py` initializes physical devices per tile with reproducible, tile-specific seeds. Each tile receives its own slice of the PyTorch initialization and applies its own sampled weight bounds. The logical scale uses the full layer dimensions. An existing `--initial-snapshot` restores its saved physical state. `--tile-initialization parent-slice` selects the historical initialization used to create matched cross-grid snapshots.

Run `check_compact_checkpoint.py` on CUDA to compare full and compact checkpoint restoration at 7 and 16 bits. `resume_tiny_capacity.py` resumes a recorded arm for one update and checks physical writes and transfer clocks.

Use the CUDA-enabled AIHWKit checkout that provides the study's native bindings. The frozen trainer, registration patch, OWT dataset and matched snapshots are separate inputs. See the [fixed protocol](../../protocols/tiny-tile-execution-b40-v1.json) and [imported measurement evidence](../../report/history/tile-execution/).
