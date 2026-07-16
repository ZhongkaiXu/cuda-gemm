#pragma once

#include "gemm/common.cuh"

namespace gemm {

void launch_naive(const GemmProblem& problem,
                  const float* a,
                  const float* b,
                  float* c,
                  cudaStream_t stream);

void launch_thread_tiled_skeleton(const GemmProblem& problem,
                                  const float* a,
                                  const float* b,
                                  float* c,
                                  cudaStream_t stream);

void launch_shared_tiled_skeleton(const GemmProblem& problem,
                                  const float* a,
                                  const float* b,
                                  float* c,
                                  cudaStream_t stream);

void launch_shared_k_tiled(const GemmProblem& problem,
                           const float* a,
                           const float* b,
                           float* c,
                           cudaStream_t stream);

void launch_shared_thread_tiled(const GemmProblem& problem,
                                const float* a,
                                const float* b,
                                float* c,
                                cudaStream_t stream);

void launch_shared_thread_tiled_double_buffer(const GemmProblem& problem,
                                              const float* a,
                                              const float* b,
                                              float* c,
                                              cudaStream_t stream);

void launch_shared_thread_tiled_cp_async(const GemmProblem& problem,
                                         const float* a,
                                         const float* b,
                                         float* c,
                                         cudaStream_t stream);

void launch_wmma_tf32(const GemmProblem& problem,
                      const float* a,
                      const float* b,
                      float* c,
                      cudaStream_t stream);

void launch_mma_sync_tf32(const GemmProblem& problem,
                          const float* a,
                          const float* b,
                          float* c,
                          cudaStream_t stream);

void launch_mma_sync_tf32_pipeline(const GemmProblem& problem,
                                   const float* a,
                                   const float* b,
                                   float* c,
                                   cudaStream_t stream);

}  // namespace gemm
