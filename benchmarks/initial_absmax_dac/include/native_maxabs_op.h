#pragma once
namespace RPU {
struct CustomMaxAbs {
  template <typename T> __device__ __forceinline__ T operator()(const T &a, const T &b) const {
    T bval = b >= (T)0.0 ? b : -b;
    T aval = a >= (T)0.0 ? a : -a;
    return (bval > aval) ? bval : aval;
  }
};
}
