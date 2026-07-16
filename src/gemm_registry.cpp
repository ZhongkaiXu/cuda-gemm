#include "gemm/kernels.cuh"

#include <algorithm>

namespace gemm {

std::vector<KernelInfo> registered_kernels() {
  return {
      {"naive",
       "One output element per CUDA thread. Baseline for correctness and profiling.",
       launch_naive},
      {"thread_tiled_skeleton",
       "Placeholder for a future per-thread tile kernel. Currently uses baseline math.",
       launch_thread_tiled_skeleton},
      {"shared_tiled_skeleton",
       "Learning kernel: load each block's A rows and B columns into shared memory without K-tiling.",
       launch_shared_tiled_skeleton},
      {"shared_k_tiled",
       "Basic K-tiled shared-memory GEMM. Each block computes a 16x16 C output block.",
       launch_shared_k_tiled},
      {"shared_thread_tiled",
       "Shared-memory GEMM with 2x2 per-thread register tile, K tile 32, over a 32x32 output block.",
       launch_shared_thread_tiled},
      {"shared_thread_tiled_double_buffer",
       "Synchronous double-buffer learning version of shared_thread_tiled.",
       launch_shared_thread_tiled_double_buffer},
      {"shared_thread_tiled_cp_async",
       "cp.async double-buffer version of shared_thread_tiled.",
       launch_shared_thread_tiled_cp_async},
      {"wmma_tf32",
       "Learning Tensor Core kernel using WMMA TF32, 16 warps per 64x128 output block.",
       launch_wmma_tf32},
      {"mma_sync_tf32",
       "Low-level Tensor Core kernel using inline PTX mma.sync TF32 on sm_80+. One warp computes a 16x32 output tile.",
       launch_mma_sync_tf32},
      {"mma_sync_tf32_pipeline",
       "Pipelined inline-PTX TF32 kernel with cp.async double buffering and bank-aware shared-memory layouts.",
       launch_mma_sync_tf32_pipeline},
  };
}

const KernelInfo* find_kernel(const std::string& name) {
  static const std::vector<KernelInfo> kernels = registered_kernels();
  const auto it = std::find_if(kernels.begin(), kernels.end(),
                              [&](const KernelInfo& kernel) {
                                return kernel.name == name;
                              });
  return it == kernels.end() ? nullptr : &(*it);
}

}  // namespace gemm
