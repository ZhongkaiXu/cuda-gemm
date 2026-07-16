#include "gemm/host_utils.hpp"
#include "gemm/kernels.cuh"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct ErrorTolerance {
  double abs = 1.0e-3;
  double rel = 1.0e-4;
};

ErrorTolerance tolerance_for_kernel(const gemm::KernelInfo& kernel) {
  if (kernel.name == "wmma_tf32" || kernel.name == "mma_sync_tf32" ||
      kernel.name == "mma_sync_tf32_pipeline") {
    return {5.0e-2, 2.0e-2};
  }
  return {};
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count_ * sizeof(float)));
  }

  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* get() { return ptr_; }
  const float* get() const { return ptr_; }

  void copy_from_host(const std::vector<float>& host) {
    CUDA_CHECK(cudaMemcpy(ptr_, host.data(), count_ * sizeof(float),
                          cudaMemcpyHostToDevice));
  }

  std::vector<float> copy_to_host() const {
    std::vector<float> host(count_);
    CUDA_CHECK(cudaMemcpy(host.data(), ptr_, count_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  float* ptr_ = nullptr;
  std::size_t count_ = 0;
};

void run_case(const gemm::GemmProblem& problem) {
  const auto a_host = gemm::make_random_vector(
      static_cast<std::size_t>(problem.m) * problem.k, 17);
  const auto b_host = gemm::make_random_vector(
      static_cast<std::size_t>(problem.k) * problem.n, 29);
  const auto c_initial = gemm::make_random_vector(
      static_cast<std::size_t>(problem.m) * problem.n, 41);

  auto expected = c_initial;
  gemm::cpu_gemm(problem, a_host, b_host, expected);

  DeviceBuffer a_dev(a_host.size());
  DeviceBuffer b_dev(b_host.size());
  DeviceBuffer c_dev(c_initial.size());
  a_dev.copy_from_host(a_host);
  b_dev.copy_from_host(b_host);

  for (const auto& kernel : gemm::registered_kernels()) {
    c_dev.copy_from_host(c_initial);
    kernel.launch(problem, a_dev.get(), b_dev.get(), c_dev.get(), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto actual = c_dev.copy_to_host();

    const double abs_err = gemm::max_abs_error(actual, expected);
    const double rel_err = gemm::max_relative_error(actual, expected);
    const ErrorTolerance tolerance = tolerance_for_kernel(kernel);
    if (abs_err > tolerance.abs || rel_err > tolerance.rel) {
      throw std::runtime_error("Kernel " + kernel.name +
                               " failed correctness check. abs_err=" +
                               std::to_string(abs_err) +
                               " rel_err=" + std::to_string(rel_err));
    }
  }
}

}  // namespace

int main() {
  try {
    const std::vector<gemm::GemmProblem> cases = {
        {1, 1, 1, 1.0f, 0.0f},
        {8, 8, 8, 1.0f, 0.0f},
        {16, 16, 8, 1.0f, 0.0f},
        {64, 32, 8, 1.0f, 0.0f},
        {64, 64, 32, 0.75f, 0.25f},
        {31, 17, 23, 1.0f, 0.0f},
        {64, 65, 33, 0.75f, 0.25f},
    };

    for (const auto& problem : cases) {
      run_case(problem);
    }

    std::cout << "All GEMM correctness checks passed.\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
