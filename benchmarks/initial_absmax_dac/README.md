# Initial AbsMax plus deterministic vector4 DAC

This standalone AIHWKit I/O component fuses initial AbsMax and deterministic input DAC in one CUDA kernel. It uses AIHWKit I/O properties independently of the dataset or optimizer. The historical C ABI/symbol names are retained to preserve the original source bytes.

## Supported domain

Aligned contiguous row-major FP32, batch >= 2, width 4..16384 divisible by four; raw AbsMax without threshold/EMA, deterministic input DAC without stochastic rounding/input noise, no completion mask or per-vector BM. Unsupported requests are declined before dispatch. The kernel retains the original CUB reduction policy/tree/+zero initialization, `rint` ties-to-even, clipping/asymmetry and DAC macro order.

This is a standalone component, not an enabled native I/O hook. Native caller ownership/admission, curand allocation, fallback/retries, model gradients and complete update/evaluation integration require separate validation. A component result does not establish a full-training speedup.

## Build and verification sources

The original target is CUDA 12.9 / SM103. Compile `initial_nm_dac_fused.cu` with `-Iinclude -O3 -std=c++17 --ftz=false --cudart=shared -shared -Xcompiler -fPIC` and the intended architecture. Build `initial_nm_dac_reference.cpp` as a C++17 shared library against the same toolkit headers/runtime, with `-Iinclude`. Use an isolated build/output directory; never replace the shared AIHWKit extension. A different target or rebuilt library needs appropriate qualification before claiming that binary was tested.

The reference helper wraps original native C probes plus explicit CUDA resets/D2D copy behind one common C API per arm. It owns no GPU scratch or streams. Common allocations/offsets/scratch are outside the component timing; they must be accounted for separately in complete-operation comparisons.

The numeric/timing Python sources expect immutable deployment/plan files and package renaming (`probe.py`, `numeric_probe.py`, `timing.py`). This source directory is not itself such a frozen runnable package. The archived scripts retain the historical deployment workflow. See [archived component measurements](../../report/history/initial-absmax-dac/) for timing and validation scope.
