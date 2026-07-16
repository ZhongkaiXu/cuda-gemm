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
// One warp computes a 16x32 output tile by issuing four m16n8k8 instructions.
// All four N-side slices reuse the same A fragment, mirroring the useful
// "reuse A" idea from the WMMA line while exposing the actual per-lane register
// layout. The next step can replace the direct global loads below with shared
// memory + ldmatrix.
constexpr int kMmaTileM = 16;
constexpr int kMmaTileN = 8;
constexpr int kMmaTileK = 8;
constexpr int kKUnroll = 4;
constexpr int kWarpMmaTilesN = 4;
constexpr int kWarpOutputN = kWarpMmaTilesN * kMmaTileN;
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

__device__ __forceinline__ void mma_m16n8k8_tf32(unsigned a0,
                                                 unsigned a1,
                                                 unsigned a2,
                                                 unsigned a3,
                                                 unsigned b0,
                                                 unsigned b1,
                                                 float& d0,
                                                 float& d1,
                                                 float& d2,
                                                 float& d3) {
  // A uses four .b32 TF32 registers, B uses two .b32 TF32 registers, and
  // C/D use four FP32 accumulator registers per lane.
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
                                                unsigned& a0,
                                                unsigned& a1,
                                                unsigned& a2,
                                                unsigned& a3) {
  // PTX m16n8k8 TF32 A fragment layout:
  //   a0 -> row group_id,     col thread_id_in_group
  //   a1 -> row group_id + 8, col thread_id_in_group
  //   a2 -> row group_id,     col thread_id_in_group + 4
  //   a3 -> row group_id + 8, col thread_id_in_group + 4
  const int row_a0 = row0 + group_id;
  const int row_a1 = row0 + group_id + 8;
  const int col_a0 = kk0 + thread_id_in_group;
  const int col_a2 = kk0 + thread_id_in_group + 4;

  a0 = float_to_tf32_bits(a[row_a0 * problem.k + col_a0]);
  a1 = float_to_tf32_bits(a[row_a1 * problem.k + col_a0]);
  a2 = float_to_tf32_bits(a[row_a0 * problem.k + col_a2]);
  a3 = float_to_tf32_bits(a[row_a1 * problem.k + col_a2]);
}

__device__ __forceinline__ void load_b_fragment(GemmProblem problem,
                                                const float* __restrict__ b,
                                                int kk0,
                                                int col0,
                                                int group_id,
                                                int thread_id_in_group,
                                                unsigned& b0,
                                                unsigned& b1) {
  // PTX m16n8k8 TF32 B fragment layout:
  //   b0 -> row thread_id_in_group,     col group_id
  //   b1 -> row thread_id_in_group + 4, col group_id
  //
  // The instruction qualifier is .col for operand B, but because we manually
  // assemble the register fragment, the source matrix can remain row-major.
  const int row_b0 = kk0 + thread_id_in_group;
  const int row_b1 = kk0 + thread_id_in_group + 4;
  const int col_b = col0 + group_id;

  b0 = float_to_tf32_bits(b[row_b0 * problem.n + col_b]);
  b1 = float_to_tf32_bits(b[row_b1 * problem.n + col_b]);
}

__device__ __forceinline__ void store_accumulator_fragment(
    GemmProblem problem,
    float acc0,
    float acc1,
    float acc2,
    float acc3,
    float* __restrict__ c,
    int row0,
    int col0,
    int group_id,
    int thread_id_in_group) {
  // PTX m16n8k8 accumulator layout:
  //   c0/c1 -> row group_id,     adjacent columns
  //   c2/c3 -> row group_id + 8, adjacent columns
  //
  // Keep these stores explicit. Dynamic acc[i] indexing can make ptxas spill
  // accumulator arrays to local memory, which is poisonous for small MMA tiles.
  const int row_a = row0 + group_id;
  const int row_b = row_a + 8;
  const int col_a = col0 + thread_id_in_group * 2;
  const int offset00 = row_a * problem.n + col_a;
  const int offset01 = offset00 + 1;
  const int offset10 = row_b * problem.n + col_a;
  const int offset11 = offset10 + 1;

  c[offset00] = problem.alpha * acc0 + problem.beta * c[offset00];
  c[offset01] = problem.alpha * acc1 + problem.beta * c[offset01];
  c[offset10] = problem.alpha * acc2 + problem.beta * c[offset10];
  c[offset11] = problem.alpha * acc3 + problem.beta * c[offset11];
}

__device__ __forceinline__ void store_accumulator_fragment_direct(
    const GemmProblem problem,
    float acc0,
    float acc1,
    float acc2,
    float acc3,
    float* __restrict__ c,
    int row0,
    int col0,
    int group_id,
    int thread_id_in_group) {
  // Benchmark hot path: alpha=1, beta=0. Avoid the extra global C load and
  // scalar multiply/add used by the generic epilogue.
  const int row_a = row0 + group_id;
  const int row_b = row_a + 8;
  const int col_a = col0 + thread_id_in_group * 2;
  const int offset00 = row_a * problem.n + col_a;
  const int offset10 = row_b * problem.n + col_a;

  c[offset00] = acc0;
  c[offset00 + 1] = acc1;
  c[offset10] = acc2;
  c[offset10 + 1] = acc3;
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

  float acc00 = 0.0f;
  float acc01 = 0.0f;
  float acc02 = 0.0f;
  float acc03 = 0.0f;
  float acc10 = 0.0f;
  float acc11 = 0.0f;
  float acc12 = 0.0f;
  float acc13 = 0.0f;
  float acc20 = 0.0f;
  float acc21 = 0.0f;
  float acc22 = 0.0f;
  float acc23 = 0.0f;
  float acc30 = 0.0f;
  float acc31 = 0.0f;
  float acc32 = 0.0f;
  float acc33 = 0.0f;

  for (int k0 = 0; k0 < problem.k; k0 += kKUnroll * kMmaTileK) {
#pragma unroll
    for (int unroll_idx = 0; unroll_idx < kKUnroll; ++unroll_idx) {
      const int kk0 = k0 + unroll_idx * kMmaTileK;
      if (kk0 >= problem.k) {
        continue;
      }

      unsigned a0;
      unsigned a1;
      unsigned a2;
      unsigned a3;
      unsigned b00;
      unsigned b01;
      unsigned b10;
      unsigned b11;
      unsigned b20;
      unsigned b21;
      unsigned b30;
      unsigned b31;

      load_a_fragment(problem, a, row0, kk0, group_id, thread_id_in_group,
                      a0, a1, a2, a3);
      load_b_fragment(problem, b, kk0, col0, group_id, thread_id_in_group,
                      b00, b01);
      load_b_fragment(problem, b, kk0, col0 + kMmaTileN, group_id,
                      thread_id_in_group, b10, b11);
      load_b_fragment(problem, b, kk0, col0 + 2 * kMmaTileN, group_id,
                      thread_id_in_group, b20, b21);
      load_b_fragment(problem, b, kk0, col0 + 3 * kMmaTileN, group_id,
                      thread_id_in_group, b30, b31);

      mma_m16n8k8_tf32(a0, a1, a2, a3, b00, b01, acc00, acc01, acc02,
                        acc03);
      mma_m16n8k8_tf32(a0, a1, a2, a3, b10, b11, acc10, acc11, acc12,
                        acc13);
      mma_m16n8k8_tf32(a0, a1, a2, a3, b20, b21, acc20, acc21, acc22,
                        acc23);
      mma_m16n8k8_tf32(a0, a1, a2, a3, b30, b31, acc30, acc31, acc32,
                        acc33);
    }
  }

  if (problem.alpha == 1.0f && problem.beta == 0.0f) {
    store_accumulator_fragment_direct(problem, acc00, acc01, acc02, acc03, c,
                                      row0, col0, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc10, acc11, acc12, acc13, c,
                                      row0,
                                      col0 + kMmaTileN, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc20, acc21, acc22, acc23, c,
                                      row0,
                                      col0 + 2 * kMmaTileN, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc30, acc31, acc32, acc33, c,
                                      row0,
                                      col0 + 3 * kMmaTileN, group_id,
                                      thread_id_in_group);
    return;
  }

  store_accumulator_fragment(problem, acc00, acc01, acc02, acc03, c, row0,
                             col0, group_id,
                             thread_id_in_group);
  store_accumulator_fragment(problem, acc10, acc11, acc12, acc13, c, row0,
                             col0 + kMmaTileN,
                             group_id, thread_id_in_group);
  store_accumulator_fragment(problem, acc20, acc21, acc22, acc23, c, row0,
                             col0 + 2 * kMmaTileN,
                             group_id, thread_id_in_group);
  store_accumulator_fragment(problem, acc30, acc31, acc32, acc33, c, row0,
                             col0 + 3 * kMmaTileN,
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
