#include "bound_management_row_reuse.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void checkRows(RPU::CudaContext &context, int features) {
  constexpr int batch = 4097;
  constexpr int width = 135;
  std::vector<float> weights(features * width);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = (static_cast<int>(i % 5) - 2) * 0.25f;
  }
  std::vector<float> input(batch * features, 0.0f);
  RPU::CudaArray<float> dev_weights(&context, weights.size(), weights.data());
  RPU::CudaArray<float> dev_input(&context, input.size(), input.data());
  RPU::CudaArray<float> dev_output(&context, batch * width);
  dev_output.setConst(7.0f);
  RPU::detail::BoundManagementRowReuse reuse(&context);
  reuse.begin(dev_weights.getDataConst(), dev_input.getDataConst(), batch, features, width);
  check(reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "unchanged input did not reuse the result");

  const std::vector<int> changed{0, 19, batch - 1};
  for (auto row : changed) {
    for (int feature = 0; feature < features; ++feature) {
      input[row * features + feature] = ((feature + row) % 2 ? -0.25f : 0.5f);
    }
  }
  dev_input.assign(input.data());
  check(reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "sparse retry did not use the row kernel");
  const auto actual = dev_output.cpu();
  auto expected = std::vector<float>(batch * width, 7.0f);
  for (auto row : changed) {
    for (int col = 0; col < width; ++col) {
      float sum = 0.0f;
      for (int feature = 0; feature < features; ++feature) {
        sum = std::fma(weights[feature * width + col], input[row * features + feature], sum);
      }
      expected[row * width + col] = std::fma(1.0f, sum, 0.0f);
    }
  }
  check(actual == expected, "selected rows differ from the reference or touched untouched rows");

  for (int row = 0; row < batch; ++row) {
    input[row * features] = 1.0f;
  }
  dev_input.assign(input.data());
  check(!reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "dense retry should fall back");
  dev_output.setConst(9.0f);
  check(reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "input snapshot did not advance after a dense fallback");
  check(dev_output.cpu() == std::vector<float>(batch * width, 9.0f),
        "unchanged input wrote to the output");

  input[0] = std::numeric_limits<float>::quiet_NaN();
  dev_input.assign(input.data());
  check(!reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "nonfinite input should fall back");
  input[0] = 1.0f;
  dev_input.assign(input.data());
  reuse.begin(dev_weights.getDataConst(), dev_input.getDataConst(), batch, features, width);
  check(reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "new forward did not reset eligibility");

  weights[0] = 17.0f;
  dev_weights.assign(weights.data());
  reuse.begin(dev_weights.getDataConst(), dev_input.getDataConst(), batch, features, width);
  check(!reuse.tryCompute(dev_weights.getDataConst(), dev_input.getDataConst(), dev_output.getData()),
        "out-of-range weights should fall back");
  std::cout << "Passed row reuse branches for " << features << " features\n";
}

} // namespace

int main() {
  RPU::CudaContext context;
  checkRows(context, 128);
  checkRows(context, 256);
}
