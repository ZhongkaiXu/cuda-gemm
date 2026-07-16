#include "gemm/kernels.cuh"

#include <stdexcept>

namespace gemm {
namespace {

// First low-level Tensor Core learning kernel.
//
// This kernel intentionally avoids WMMA fragments. Each warp manually builds
// the register fragments required by:
//
//   mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
//
// One warp computes a 16x16 output tile by issuing two m16n8k8 instructions:
// the left 16x8 half and the right 16x8 half. A is reused across both halves,
// which mirrors the useful "reuse A" idea from the WMMA line while exposing the
// actual per-lane register layout. The next step can replace the direct global
// loads below with shared memory + ldmatrix.
constexpr int kMmaTileM = 16;
constexpr int kMmaTileN = 8;
constexpr int kMmaTileK = 8;
constexpr int kWarpOutputN = 2 * kMmaTileN;
constexpr int kWarpSize = 32;

constexpr int kBlockWarpRows = 4;
constexpr int kBlockWarpCols = 2;
constexpr int kWarpsPerBlock = kBlockWarpRows * kBlockWarpCols;
constexpr int kBlockTileM = kBlockWarpRows * kMmaTileM;
constexpr int kBlockTileN = kBlockWarpCols * kWarpOutputN;

__device__ __forceinline__ unsigned float_to_tf32_bits(float value) {
  unsigned bits = 0;
  asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
  return bits;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(const unsigned a[4],
                                                 const unsigned b[2],
                                                 float d[4]) {
  // A uses four .b32 TF32 registers, B uses two .b32 TF32 registers, and
  // C/D use four FP32 accumulator registers per lane.
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
        "r"(b[1]));
}

__device__ void compute_fallback_tile(GemmProblem problem,
                                      const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      float* __restrict__ c,
                                      int row0,
                                      int col0,
                                      int lane) {
  for (int idx = lane; idx < kMmaTileM * kWarpOutputN; idx += kWarpSize) {
    const int local_row = idx / kWarpOutputN;
    const int local_col = idx % kWarpOutputN;
    const int row = row0 + local_row;
    const int col = col0 + local_col;

    if (row >= problem.m || col >= problem.n) {
      continue;
    }

    float acc = 0.0f;
    for (int kk = 0; kk < problem.k; ++kk) {
      acc += a[row * problem.k + kk] * b[kk * problem.n + col];
    }

    const int offset = row * problem.n + col;
    c[offset] = problem.alpha * acc + problem.beta * c[offset];
  }
}

__device__ __forceinline__ void load_a_fragment(GemmProblem problem,
                                                const float* __restrict__ a,
                                                int row0,
                                                int kk0,
                                                int group_id,
                                                int thread_id_in_group,
                                                unsigned frag[4]) {
  // PTX m16n8k8 TF32 A fragment layout:
  //   a0 -> row group_id,     col thread_id_in_group
  //   a1 -> row group_id + 8, col thread_id_in_group
  //   a2 -> row group_id,     col thread_id_in_group + 4
  //   a3 -> row group_id + 8, col thread_id_in_group + 4
  const int row_a0 = row0 + group_id;
  const int row_a1 = row0 + group_id + 8;
  const int col_a0 = kk0 + thread_id_in_group;
  const int col_a2 = kk0 + thread_id_in_group + 4;

  frag[0] = float_to_tf32_bits(a[row_a0 * problem.k + col_a0]);
  frag[1] = float_to_tf32_bits(a[row_a1 * problem.k + col_a0]);
  frag[2] = float_to_tf32_bits(a[row_a0 * problem.k + col_a2]);
  frag[3] = float_to_tf32_bits(a[row_a1 * problem.k + col_a2]);
}

__device__ __forceinline__ void load_b_fragment(GemmProblem problem,
                                                const float* __restrict__ b,
                                                int kk0,
                                                int col0,
                                                int group_id,
                                                int thread_id_in_group,
                                                unsigned frag[2]) {
  // PTX m16n8k8 TF32 B fragment layout:
  //   b0 -> row thread_id_in_group,     col group_id
  //   b1 -> row thread_id_in_group + 4, col group_id
  //
  // The instruction qualifier is .col for operand B, but because we manually
  // assemble the register fragment, the source matrix can remain row-major.
  const int row_b0 = kk0 + thread_id_in_group;
  const int row_b1 = kk0 + thread_id_in_group + 4;
  const int col_b = col0 + group_id;

  frag[0] = float_to_tf32_bits(b[row_b0 * problem.n + col_b]);
  frag[1] = float_to_tf32_bits(b[row_b1 * problem.n + col_b]);
}

__device__ __forceinline__ void store_accumulator_fragment(
    GemmProblem problem,
    const float acc[4],
    float* __restrict__ c,
    int row0,
    int col0,
    int group_id,
    int thread_id_in_group) {
  // PTX m16n8k8 accumulator layout:
  //   c0/c1 -> row group_id,     adjacent columns
  //   c2/c3 -> row group_id + 8, adjacent columns
  for (int i = 0; i < 4; ++i) {
    const int local_row = (i < 2) ? group_id : group_id + 8;
    const int local_col = thread_id_in_group * 2 + (i & 1);
    const int row = row0 + local_row;
    const int col = col0 + local_col;
    const int offset = row * problem.n + col;

    c[offset] = problem.alpha * acc[i] + problem.beta * c[offset];
  }
}

__global__ void mma_sync_tf32_kernel(GemmProblem problem,
                                     const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;

  if (warp_id >= kWarpsPerBlock) {
    return;
  }

  const int warp_tile_row = warp_id / kBlockWarpCols;
  const int warp_tile_col = warp_id % kBlockWarpCols;

  const int row0 = blockIdx.y * kBlockTileM + warp_tile_row * kMmaTileM;
  const int col0 = blockIdx.x * kBlockTileN + warp_tile_col * kWarpOutputN;

  const bool full_tile = row0 + kMmaTileM <= problem.m &&
                         col0 + kWarpOutputN <= problem.n &&
                         problem.k % kMmaTileK == 0;

  if (!full_tile) {
    compute_fallback_tile(problem, a, b, c, row0, col0, lane);
    return;
  }

  const int group_id = lane >> 2;
  const int thread_id_in_group = lane & 3;

  float acc_left[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_right[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int kk0 = 0; kk0 < problem.k; kk0 += kMmaTileK) {
    unsigned a_frag[4];
    unsigned b_frag_left[2];
    unsigned b_frag_right[2];

    load_a_fragment(problem, a, row0, kk0, group_id, thread_id_in_group,
                    a_frag);
    load_b_fragment(problem, b, kk0, col0, group_id, thread_id_in_group,
                    b_frag_left);
    load_b_fragment(problem, b, kk0, col0 + kMmaTileN, group_id,
                    thread_id_in_group, b_frag_right);

    mma_m16n8k8_tf32(a_frag, b_frag_left, acc_left);
    mma_m16n8k8_tf32(a_frag, b_frag_right, acc_right);
  }

  store_accumulator_fragment(problem, acc_left, c, row0, col0, group_id,
                             thread_id_in_group);
  store_accumulator_fragment(problem, acc_right, c, row0, col0 + kMmaTileN,
                             group_id, thread_id_in_group);
}

}  // namespace

void launch_mma_sync_tf32(const GemmProblem& problem,
                          const float* a,
                          const float* b,
                          float* c,
                          cudaStream_t stream) {
  if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
    throw std::invalid_argument("GEMM dimensions must be positive");
  }

  const dim3 block(kWarpsPerBlock * kWarpSize);
  const dim3 grid((problem.n + kBlockTileN - 1) / kBlockTileN,
                  (problem.m + kBlockTileM - 1) / kBlockTileM);

  mma_sync_tf32_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace gemm
