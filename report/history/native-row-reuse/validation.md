# Native forward BM row reuse

The review branch is `perf/runtime` at `4a671868` with the implementation and test in the working tree. The historical branch is `archive/runtime-injected-20261124` at `db991b16`. The row reuse reference is `fdac4e2` and original job `117979`. The existing output-gradient fix index was preserved in stash `898ace40`.

The native path adds the default-off forward `IOParameters.bm_reuse_rows` flag. A failed first full GEMM attempt captures the prepared input for subsequent shared iterative BM retries. Sparse retries update the corresponding rows of the original raw output buffer. Dense retries use the original full GEMM. The existing I/O path continues to perform BM and output processing.

## Local checks

- Release CUDA build with CUDA 12.9, MKL, and architectures 103 and 120. The final incremental build completed with the extension loaded directly from the isolated build. See [build](build-final.log) and [loaded runtime](runtime.log).
- The fresh extension SHA-256 is `ed25aeb4de6456cffc94a7565756b61232d17d230613c54fa2c78bbceffaf087`.
- `python3 -m pytest -p no:cacheprovider -q tests/test_bm_row_reuse.py tests/test_bound_management.py tests/test_bbm_per_vector.py` passed all 322 tests, including the CUDA cases, on an RTX PRO 6000 Blackwell (SM 12.0). The feature regression exercises the native fallback on this architecture. See [pytest output](pytest.log).
- An isolated driver linked the same native static libraries and executed the row detection and partial GEMM kernels on that GPU. Its 128- and 256-feature cases passed. It checked untouched output rows, sparse results against sequential FMA, dense fallback, snapshot advancement, invalid inputs and weights, and reset between reads. See [driver](check_row_reuse.cpp) and [GPU output](kernel-check.log).
- `git diff --check` and `pycodestyle` for the changed Python files passed.

The B300 native fast path and matched performance comparison remain unverified. The historical full-update speed result belongs to its frozen injected build.
