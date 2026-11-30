// Standalone timing reference only. No native hook/interposition or CUDA kernel.
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <new>
#include "sout_prepared_head.h"

using Validate = int (*)(float *, float *, float *, int *, int *, const float *,
                         size_t, size_t, float, float, float, unsigned);
using Fused = int (*)(float *, float *, float *, int *, int *, const float *,
                     size_t, size_t, float, float, float, unsigned, void *);
using Max = int (*)(void *, size_t *, int, const float *,
                   const RPU::SoutPreparedHeadView *, float *, const uint64_t *, void *);
using Dac = int (*)(float *, const float *, const float *, void *, const int *,
                   size_t, size_t, float, float, float, int, int, int, int, int *, void *);
struct Context {
  size_t width, batch, bytes;
  void *temporary;
  const uint64_t *offsets;
  Validate validate;
  Fused fused;
  Max max;
  Dac dac;
  uint64_t calls[2] = {0, 0};
};

extern "C" void *sout_nm_dac_reference_create_v1(
    size_t width, size_t batch, void *temporary, size_t bytes,
    const uint64_t *offsets, void *validate, void *fused, void *max, void *dac) {
  if (width < 4 || width > 16384 || width % 4 || batch < 2 || batch > INT32_MAX ||
      batch > SIZE_MAX / width / sizeof(float) || !temporary || !bytes || !offsets ||
      reinterpret_cast<uintptr_t>(offsets) % alignof(uint64_t) ||
      !validate || !fused || !max || !dac) return nullptr;
  return new (std::nothrow) Context{width, batch, bytes, temporary, offsets,
      reinterpret_cast<Validate>(validate), reinterpret_cast<Fused>(fused),
      reinterpret_cast<Max>(max), reinterpret_cast<Dac>(dac)};
}

extern "C" int sout_nm_dac_reference_run_v1(
    void *pointer, int mode, float *output, float *nm, float *scales,
    int *exceeded, int *any, const float *input, float bound, float resolution,
    float asymmetry, unsigned options, void *stream_pointer) {
  if (!pointer || (mode != 0 && mode != 1)) return cudaErrorInvalidValue;
  auto &c = *static_cast<Context *>(pointer);
  int result;
  if (mode == 1) {
    result = c.fused(output, nm, scales, exceeded, any, input, c.width, c.batch,
                     bound, resolution, asymmetry, options, stream_pointer);
  } else {
    if (!c.validate(output, nm, scales, exceeded, any, input, c.width, c.batch,
                    bound, resolution, asymmetry, options)) return cudaErrorInvalidValue;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
    cudaStreamCaptureStatus capture;
    auto status = cudaStreamIsCapturing(stream, &capture);
    if (status != cudaSuccess) return status;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorInvalidValue;
    RPU::SoutPreparedHeadView view{nullptr, nullptr, nullptr, nullptr, c.width, c.batch, 1};
    size_t bytes = c.bytes;
    result = c.max(c.temporary, &bytes, 0, input, &view, nm, c.offsets, stream_pointer);
    if (result) return result;
    // These explicit reset/copy calls are part of this direct-primitives
    // reference. Native caller uses its own array reset and BLAS copy; no
    // claim about native caller/pipeline wall time is made here.
    status = cudaMemsetAsync(exceeded, 0, c.batch * sizeof(int), stream);
    if (status != cudaSuccess) return status;
    status = cudaMemsetAsync(any, 0, sizeof(int), stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(scales, nm, c.batch * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return status;
    const int blocks = static_cast<int>((c.width * c.batch + 511) / 512 < 296 ?
        (c.width * c.batch + 511) / 512 : 296);
    int selected = -1;
    result = c.dac(output, input, scales, nullptr, nullptr, c.width, c.batch,
                   bound, resolution, asymmetry, 0, blocks, 512, 1, &selected, stream_pointer);
    if (!result && selected != 1) return cudaErrorInvalidValue;
  }
  if (!result) ++c.calls[mode];
  return result;
}

extern "C" int sout_nm_dac_reference_counts_v1(void *pointer, uint64_t *out, size_t count) {
  if (!pointer || !out || count != 2) return 1;
  const auto &c = *static_cast<Context *>(pointer);
  out[0] = c.calls[0]; out[1] = c.calls[1];
  return 0;
}
extern "C" void sout_nm_dac_reference_destroy_v1(void *pointer) {
  // Host metadata only. Caller must complete its stream before releasing GPU
  // buffers. This helper owns no scratch, stream, library handle or GPU memory.
  delete static_cast<Context *>(pointer);
}
