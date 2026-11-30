// Standalone component only. No constructor, native interposer or training hook.
// Original CUB policy/tree, absmax operator and DAC macros are pinned by builder.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "native_cub_namespace.h"
#include "native_maxabs_op.h"
#include "native_input_dac_macros.h"

namespace sout_initial_nm_dac {
using Offset = uint64_t;
using PolicyHub = RPU::cub::detail::reduce::policy_hub<float, Offset, RPU::CustomMaxAbs>;
using Policy = typename PolicyHub::Policy1000;
using ReducePolicy = typename Policy::ReducePolicy;
using Agent = RPU::cub::detail::reduce::AgentReduce<
    ReducePolicy, const float *, float *, Offset, RPU::CustomMaxAbs, float>;
constexpr int Threads = ReducePolicy::BLOCK_THREADS;

// This repeats the original DeviceSegmentedReduceKernel's AgentReduce,
// NormalizeReductionOutput and finalize_and_store_aggregate calls. All row
// segments are nonempty and uniformly width elements, as in nativeMaximizer.
__global__ __launch_bounds__(Threads) void fused(
    float *output, float *nm_scales, float *input_scales,
    int *exceeded, int *any_exceeded, const float *input,
    size_t width, float bound, float resolution, float asymmetry) {
  __shared__ typename Agent::TempStorage reduce_storage;
  __shared__ float shared_scale;
  const Offset row = blockIdx.x;
  const Offset segment_begin = row * width;
  const Offset segment_end = segment_begin + width;
  RPU::CustomMaxAbs reduction_op;
  float block_aggregate = Agent(reduce_storage, input, reduction_op)
                              .ConsumeRange(segment_begin, segment_end);
  RPU::cub::NormalizeReductionOutput(block_aggregate, segment_begin, input);
  if (threadIdx.x == 0) {
    RPU::cub::detail::reduce::finalize_and_store_aggregate(
        nm_scales + row, reduction_op, 0.0f, block_aggregate);
    shared_scale = nm_scales[row];
    input_scales[row] = shared_scale;
    exceeded[row] = 0;
    if (row == 0) *any_exceeded = 0;
  }
  __syncthreads();
  using T = float;
  const T svalue = shared_scale;
  const T bu = bound, bl = -bound, res = resolution;
  const size_t groups = width / 4;
  for (size_t group = threadIdx.x; group < groups; group += blockDim.x) {
    const size_t idx = row * groups + group;
    const float4 packed = reinterpret_cast<const float4 *>(input)[idx];
    T values[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      T value = values[lane];
      APPLY_INPUT_NOISE_MANAGMENT(svalue);
      DISCRETIZE_VALUE;
      BOUND_CHECK;
      APPLY_ASYMMETRY;
      values[lane] = value;
    }
    reinterpret_cast<float4 *>(output)[idx] =
        make_float4(values[0], values[1], values[2], values[3]);
  }
}

struct Region { uintptr_t begin, end; };
bool region(const void *pointer, size_t bytes, size_t alignment, Region &out) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  if (!address || !bytes || address % alignment || bytes > UINTPTR_MAX - address) return false;
  out = {address, address + bytes};
  return true;
}
bool disjoint(const Region &a, const Region &b) {
  return a.end <= b.begin || b.end <= a.begin;
}
bool valid(float *output, float *nm_scales, float *input_scales, int *exceeded,
           int *any_exceeded, const float *input, size_t width, size_t batch,
           float bound, float resolution, float asymmetry, unsigned options) {
  // Options!=0 declines transposed/noisy/SR/masked/per-vector requests.
  // Batch1 uses a different nativeDeviceReduce path and is deliberately absent.
  if (options || width < 4 || width > 16384 || width % 4 || batch < 2 ||
      batch > static_cast<size_t>(INT32_MAX) ||
      !std::isfinite(bound) || bound <= 0.0f ||
      !std::isfinite(resolution) || !std::isfinite(asymmetry) ||
      std::fabs(asymmetry) > 1.0f ||
      batch > SIZE_MAX / width / sizeof(float)) return false;
  const size_t values_bytes = width * batch * sizeof(float);
  const size_t row_bytes = batch * sizeof(float);
  Region regions[6];
  if (!region(output, values_bytes, alignof(float4), regions[0]) ||
      !region(nm_scales, row_bytes, alignof(float), regions[1]) ||
      !region(input_scales, row_bytes, alignof(float), regions[2]) ||
      !region(exceeded, batch * sizeof(int), alignof(int), regions[3]) ||
      !region(any_exceeded, sizeof(int), alignof(int), regions[4]) ||
      !region(input, values_bytes, alignof(float4), regions[5])) return false;
  for (int i = 0; i < 6; ++i)
    for (int j = i + 1; j < 6; ++j)
      if (!disjoint(regions[i], regions[j])) return false;
  return true;
}
} // namespace sout_initial_nm_dac

extern "C" int sout_initial_nm_dac_validate_v1(
    float *output, float *nm_scales, float *input_scales, int *exceeded,
    int *any_exceeded, const float *input, size_t width, size_t batch,
    float bound, float resolution, float asymmetry, unsigned options) {
  return sout_initial_nm_dac::valid(output, nm_scales, input_scales, exceeded,
      any_exceeded, input, width, batch, bound, resolution, asymmetry, options);
}

extern "C" int sout_initial_nm_dac_policy_v1(int *values, size_t count) {
  if (!values || count != 4) return 1;
  values[0] = CUB_VERSION;
  values[1] = sout_initial_nm_dac::Threads;
  values[2] = sout_initial_nm_dac::ReducePolicy::ITEMS_PER_THREAD;
  values[3] = sizeof(sout_initial_nm_dac::Agent::TempStorage);
  return 0;
}

extern "C" int sout_initial_nm_dac_fused_v1(
    float *output, float *nm_scales, float *input_scales, int *exceeded,
    int *any_exceeded, const float *input, size_t width, size_t batch,
    float bound, float resolution, float asymmetry, unsigned options,
    void *stream_pointer) {
  if (!sout_initial_nm_dac::valid(output, nm_scales, input_scales, exceeded,
          any_exceeded, input, width, batch, bound, resolution, asymmetry, options)) return 1;
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  cudaStreamCaptureStatus capture;
  const auto status = cudaStreamIsCapturing(stream, &capture);
  if (status != cudaSuccess) return status;
  if (capture != cudaStreamCaptureStatusNone) return 1;
  // Compiled only forSM103; the finite component caller must verifyB300.
  sout_initial_nm_dac::fused<<<static_cast<unsigned>(batch),
      sout_initial_nm_dac::Threads, 0, stream>>>(output, nm_scales,
          input_scales, exceeded, any_exceeded, input, width, bound, resolution, asymmetry);
  return cudaPeekAtLastError();
}
