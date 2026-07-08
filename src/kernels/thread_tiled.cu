#include "gemm/kernels.cuh"

#include <stdexcept>

namespace gemm {
namespace {

// TODO: Replace this simple baseline with a real per-thread tile implementation.
// Keep the public launcher stable so benchmarks can track each optimization step.
__global__ void thread_tiled_skeleton_kernel(GemmProblem problem,
                                             const float* __restrict__ a,
                                             const float* __restrict__ b,
                                             float* __restrict__ c) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row >= problem.m || col >= problem.n) {
    return;
  }

  float acc = 0.0f;
  for (int kk = 0; kk < problem.k; ++kk) {
    acc += a[row * problem.k + kk] * b[kk * problem.n + col];
  }

  const int offset = row * problem.n + col;
  c[offset] = problem.alpha * acc + problem.beta * c[offset];
}

}  // namespace

void launch_thread_tiled_skeleton(const GemmProblem& problem,
                                  const float* a,
                                  const float* b,
                                  float* c,
                                  cudaStream_t stream) {
  if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
    throw std::invalid_argument("GEMM dimensions must be positive");
  }

  const dim3 block(16, 16);
  const dim3 grid((problem.n + block.x - 1) / block.x,
                  (problem.m + block.y - 1) / block.y);
  thread_tiled_skeleton_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace gemm
