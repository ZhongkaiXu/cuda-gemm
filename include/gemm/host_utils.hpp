#pragma once

#include "gemm/common.cuh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gemm {

inline std::vector<float> make_random_vector(std::size_t size,
                                             uint32_t seed,
                                             float low = -1.0f,
                                             float high = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);

  std::vector<float> values(size);
  for (float& value : values) {
    value = dist(rng);
  }
  return values;
}

inline void cpu_gemm(const GemmProblem& problem,
                     const std::vector<float>& a,
                     const std::vector<float>& b,
                     std::vector<float>& c) {
  for (int row = 0; row < problem.m; ++row) {
    for (int col = 0; col < problem.n; ++col) {
      float acc = 0.0f;
      for (int kk = 0; kk < problem.k; ++kk) {
        acc += a[row * problem.k + kk] * b[kk * problem.n + col];
      }
      const int offset = row * problem.n + col;
      c[offset] = problem.alpha * acc + problem.beta * c[offset];
    }
  }
}

inline double max_abs_error(const std::vector<float>& actual,
                            const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("Vector sizes differ");
  }

  double max_error = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    max_error = std::max(max_error,
                         static_cast<double>(std::abs(actual[i] - expected[i])));
  }
  return max_error;
}

inline double max_relative_error(const std::vector<float>& actual,
                                 const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("Vector sizes differ");
  }

  double max_error = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double denom = std::max(1.0, static_cast<double>(std::abs(expected[i])));
    max_error = std::max(max_error,
                         static_cast<double>(std::abs(actual[i] - expected[i])) /
                             denom);
  }
  return max_error;
}

inline double gemm_gflops(const GemmProblem& problem, float milliseconds) {
  const double ops = 2.0 * static_cast<double>(problem.m) *
                     static_cast<double>(problem.n) *
                     static_cast<double>(problem.k);
  return ops / (static_cast<double>(milliseconds) * 1.0e6);
}

inline void print_registered_kernels() {
  std::cout << "Available custom kernels:\n";
  for (const KernelInfo& kernel : registered_kernels()) {
    std::cout << "  " << std::left << std::setw(24) << kernel.name
              << kernel.description << "\n";
  }
}

}  // namespace gemm
