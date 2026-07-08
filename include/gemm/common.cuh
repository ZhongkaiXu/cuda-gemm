#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                     \
  do {                                                                       \
    cudaError_t _err = (expr);                                               \
    if (_err != cudaSuccess) {                                               \
      throw std::runtime_error(std::string("CUDA error: ") +                \
                               cudaGetErrorString(_err) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));             \
    }                                                                        \
  } while (0)

namespace gemm {

struct GemmProblem {
  int m = 1024;
  int n = 1024;
  int k = 1024;
  float alpha = 1.0f;
  float beta = 0.0f;
};

struct KernelConfig {
  dim3 grid;
  dim3 block;
  std::size_t shared_bytes = 0;
};

using GemmLauncher = void (*)(const GemmProblem& problem,
                              const float* a,
                              const float* b,
                              float* c,
                              cudaStream_t stream);

struct KernelInfo {
  std::string name;
  std::string description;
  GemmLauncher launch = nullptr;
};

std::vector<KernelInfo> registered_kernels();
const KernelInfo* find_kernel(const std::string& name);

}  // namespace gemm
