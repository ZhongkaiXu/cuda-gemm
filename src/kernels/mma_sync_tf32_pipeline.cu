#include "gemm/kernels.cuh"

#include <stdexcept>

namespace gemm {
namespace {

// First pipelined inline-PTX TF32 kernel.
//
// The direct-load mma_sync_tf32 baseline lets every warp fetch its own A/B
// fragments from global memory. This version keeps the same 64x64 CTA tile and
// 16x32 warp tile so the benchmark isolates one change: the operand mainloop.
//
// Each CTA cooperatively stages a 64x32 A tile and a 32x64 B tile with
// cp.async. Two shared-memory stages overlap the next global-memory copy with
// the current stage's shared-load + mma.sync work.
constexpr int kMmaTileM = 16;
constexpr int kMmaTileN = 8;
constexpr int kMmaTileK = 8;
constexpr int kWarpMmaTilesN = 4;
constexpr int kWarpOutputN = kWarpMmaTilesN * kMmaTileN;
constexpr int kWarpSize = 32;

constexpr int kBlockWarpRows = 4;
constexpr int kBlockWarpCols = 2;
constexpr int kWarpsPerBlock = kBlockWarpRows * kBlockWarpCols;
constexpr int kThreadsPerBlock = kWarpsPerBlock * kWarpSize;
constexpr int kBlockTileM = kBlockWarpRows * kMmaTileM;
constexpr int kBlockTileN = kBlockWarpCols * kWarpOutputN;

constexpr int kStageK = 32;
constexpr int kStages = 2;
constexpr int kVecWidth = 4;

// A uses a padded row stride. For the m16n8k8 TF32 lane layout, the first A
// element loaded by lane (group_id, thread_id_in_group) maps to:
//
//   bank = (row * 36 + k) % 32
//        = group_id * 4 + thread_id_in_group
//        = lane_id
//
// The other three A fragment loads preserve the same one-lane-per-bank
// property. A stride of 36 floats also keeps every row 16-byte aligned for
// cp.async float4 destinations.
constexpr int kSharedAStride = kStageK + 4;

// B keeps a 64-float row stride. An XOR permutation on column bits 3-4 spreads
// the four threads in each MMA group across different banks while preserving
// each aligned float4 as a contiguous 16-byte destination.
constexpr int kSharedBStride = kBlockTileN;

static_assert(kStageK % kMmaTileK == 0, "K stage must contain whole MMA tiles");
static_assert(kStageK % kVecWidth == 0, "A stage must support float4 copies");
static_assert(kBlockTileN % kVecWidth == 0,
              "B stage must support float4 copies");

struct __align__(16) SharedStorage {
  float a[kStages][kBlockTileM][kSharedAStride];
  float b[kStages][kStageK][kSharedBStride];
};

__device__ __forceinline__ unsigned float_to_tf32_bits(float value) {
  unsigned bits = 0;
  asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
  return bits;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(const unsigned a[4],
                                                 const unsigned b[2],
                                                 float d[4]) {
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

__device__ __forceinline__ unsigned shared_ptr_to_uint(const void* ptr) {
  unsigned addr = 0;
#if defined(__CUDA_ARCH__)
  asm volatile(
      "{ .reg .u64 shared_addr; "
      "cvta.to.shared.u64 shared_addr, %1; "
      "cvt.u32.u64 %0, shared_addr; }\n"
      : "=r"(addr)
      : "l"(ptr));
#endif
  return addr;
}

__device__ __forceinline__ void cp_async_copy_16b(void* shared_dst,
                                                  const void* global_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned shared_addr = shared_ptr_to_uint(shared_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(shared_addr), "l"(global_src));
#else
  const float4 value = *reinterpret_cast<const float4*>(global_src);
  *reinterpret_cast<float4*>(shared_dst) = value;
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ int swizzle_b_col(int local_k, int logical_col) {
  return logical_col ^ ((local_k & 3) << 3);
}

__device__ __forceinline__ void load_stage_cp_async(
    GemmProblem problem,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* shared_a,
    float* shared_b,
    int block_row0,
    int block_col0,
    int k0,
    int tid) {
  constexpr int kAVectorsPerRow = kStageK / kVecWidth;
  constexpr int kBVectorsPerRow = kBlockTileN / kVecWidth;
  constexpr int kAVectorCount = kBlockTileM * kAVectorsPerRow;
  constexpr int kBVectorCount = kStageK * kBVectorsPerRow;

  static_assert(kAVectorCount == 2 * kThreadsPerBlock,
                "Each thread should issue two A copies per stage");
  static_assert(kBVectorCount == 2 * kThreadsPerBlock,
                "Each thread should issue two B copies per stage");

#pragma unroll
  for (int copy_idx = 0; copy_idx < 2; ++copy_idx) {
    const int vec_idx = tid + copy_idx * kThreadsPerBlock;
    const int local_row = vec_idx / kAVectorsPerRow;
    const int local_k = (vec_idx % kAVectorsPerRow) * kVecWidth;
    const int global_offset =
        (block_row0 + local_row) * problem.k + k0 + local_k;

    cp_async_copy_16b(shared_a + local_row * kSharedAStride + local_k,
                      a + global_offset);
  }

#pragma unroll
  for (int copy_idx = 0; copy_idx < 2; ++copy_idx) {
    const int vec_idx = tid + copy_idx * kThreadsPerBlock;
    const int local_k = vec_idx / kBVectorsPerRow;
    const int logical_col = (vec_idx % kBVectorsPerRow) * kVecWidth;
    const int physical_col = swizzle_b_col(local_k, logical_col);
    const int global_offset =
        (k0 + local_k) * problem.n + block_col0 + logical_col;

    cp_async_copy_16b(shared_b + local_k * kSharedBStride + physical_col,
                      b + global_offset);
  }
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

__device__ __forceinline__ void store_accumulator_fragment(
    GemmProblem problem,
    const float acc[4],
    float* __restrict__ c,
    int row0,
    int col0,
    int group_id,
    int thread_id_in_group) {
  for (int i = 0; i < 4; ++i) {
    const int local_row = (i < 2) ? group_id : group_id + 8;
    const int local_col = thread_id_in_group * 2 + (i & 1);
    const int offset = (row0 + local_row) * problem.n + col0 + local_col;
    c[offset] = problem.alpha * acc[i] + problem.beta * c[offset];
  }
}

__device__ __forceinline__ void store_accumulator_fragment_direct(
    GemmProblem problem,
    const float acc[4],
    float* __restrict__ c,
    int row0,
    int col0,
    int group_id,
    int thread_id_in_group) {
  for (int i = 0; i < 4; ++i) {
    const int local_row = (i < 2) ? group_id : group_id + 8;
    const int local_col = thread_id_in_group * 2 + (i & 1);
    c[(row0 + local_row) * problem.n + col0 + local_col] = acc[i];
  }
}

__global__ void mma_sync_tf32_pipeline_kernel(
    GemmProblem problem,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c) {
  __shared__ SharedStorage shared;

  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane = tid % kWarpSize;

  const int block_row0 = blockIdx.y * kBlockTileM;
  const int block_col0 = blockIdx.x * kBlockTileN;
  const int warp_tile_row = warp_id / kBlockWarpCols;
  const int warp_tile_col = warp_id % kBlockWarpCols;
  const int row0 = block_row0 + warp_tile_row * kMmaTileM;
  const int col0 = block_col0 + warp_tile_col * kWarpOutputN;

  // The cp.async fast path deliberately targets the aligned benchmark shape.
  // Keeping this condition CTA-uniform is required because the mainloop uses
  // block-wide barriers.
  const bool full_block = block_row0 + kBlockTileM <= problem.m &&
                          block_col0 + kBlockTileN <= problem.n &&
                          problem.k % kStageK == 0 &&
                          problem.n % kVecWidth == 0;

  if (!full_block) {
    compute_fallback_tile(problem, a, b, c, row0, col0, lane);
    return;
  }

  const int group_id = lane >> 2;
  const int thread_id_in_group = lane & 3;
  const int warp_local_row0 = warp_tile_row * kMmaTileM;
  const int warp_local_col0 = warp_tile_col * kWarpOutputN;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  load_stage_cp_async(problem, a, b, &shared.a[0][0][0],
                      &shared.b[0][0][0], block_row0, block_col0, 0, tid);
  cp_async_commit_group();
  cp_async_wait_all();
  __syncthreads();

  int read_stage = 0;
  for (int k0 = 0; k0 < problem.k; k0 += kStageK) {
    const int next_k0 = k0 + kStageK;
    const bool has_next_stage = next_k0 < problem.k;
    const int write_stage = read_stage ^ 1;

    if (has_next_stage) {
      load_stage_cp_async(problem, a, b, &shared.a[write_stage][0][0],
                          &shared.b[write_stage][0][0], block_row0, block_col0,
                          next_k0, tid);
      cp_async_commit_group();
    }

    const float* stage_a = &shared.a[read_stage][0][0];
    const float* stage_b = &shared.b[read_stage][0][0];

#pragma unroll
    for (int mma_k0 = 0; mma_k0 < kStageK; mma_k0 += kMmaTileK) {
      unsigned a_frag[4];
      unsigned b_frag0[2];
      unsigned b_frag1[2];
      unsigned b_frag2[2];
      unsigned b_frag3[2];

      const int a_row0 = warp_local_row0 + group_id;
      const int a_row1 = a_row0 + 8;
      const int a_k0 = mma_k0 + thread_id_in_group;
      const int a_k1 = a_k0 + 4;

      a_frag[0] =
          float_to_tf32_bits(stage_a[a_row0 * kSharedAStride + a_k0]);
      a_frag[1] =
          float_to_tf32_bits(stage_a[a_row1 * kSharedAStride + a_k0]);
      a_frag[2] =
          float_to_tf32_bits(stage_a[a_row0 * kSharedAStride + a_k1]);
      a_frag[3] =
          float_to_tf32_bits(stage_a[a_row1 * kSharedAStride + a_k1]);

      const int b_k0 = mma_k0 + thread_id_in_group;
      const int b_k1 = b_k0 + 4;
      const int b_col0 = warp_local_col0 + group_id;
      const int b_col1 = b_col0 + kMmaTileN;
      const int b_col2 = b_col1 + kMmaTileN;
      const int b_col3 = b_col2 + kMmaTileN;

      b_frag0[0] = float_to_tf32_bits(
          stage_b[b_k0 * kSharedBStride + swizzle_b_col(b_k0, b_col0)]);
      b_frag0[1] = float_to_tf32_bits(
          stage_b[b_k1 * kSharedBStride + swizzle_b_col(b_k1, b_col0)]);
      b_frag1[0] = float_to_tf32_bits(
          stage_b[b_k0 * kSharedBStride + swizzle_b_col(b_k0, b_col1)]);
      b_frag1[1] = float_to_tf32_bits(
          stage_b[b_k1 * kSharedBStride + swizzle_b_col(b_k1, b_col1)]);
      b_frag2[0] = float_to_tf32_bits(
          stage_b[b_k0 * kSharedBStride + swizzle_b_col(b_k0, b_col2)]);
      b_frag2[1] = float_to_tf32_bits(
          stage_b[b_k1 * kSharedBStride + swizzle_b_col(b_k1, b_col2)]);
      b_frag3[0] = float_to_tf32_bits(
          stage_b[b_k0 * kSharedBStride + swizzle_b_col(b_k0, b_col3)]);
      b_frag3[1] = float_to_tf32_bits(
          stage_b[b_k1 * kSharedBStride + swizzle_b_col(b_k1, b_col3)]);

      mma_m16n8k8_tf32(a_frag, b_frag0, acc0);
      mma_m16n8k8_tf32(a_frag, b_frag1, acc1);
      mma_m16n8k8_tf32(a_frag, b_frag2, acc2);
      mma_m16n8k8_tf32(a_frag, b_frag3, acc3);
    }

    if (has_next_stage) {
      cp_async_wait_all();
      __syncthreads();
      read_stage = write_stage;
    }
  }

  if (problem.alpha == 1.0f && problem.beta == 0.0f) {
    store_accumulator_fragment_direct(problem, acc0, c, row0, col0, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc1, c, row0,
                                      col0 + kMmaTileN, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc2, c, row0,
                                      col0 + 2 * kMmaTileN, group_id,
                                      thread_id_in_group);
    store_accumulator_fragment_direct(problem, acc3, c, row0,
                                      col0 + 3 * kMmaTileN, group_id,
                                      thread_id_in_group);
    return;
  }

  store_accumulator_fragment(problem, acc0, c, row0, col0, group_id,
                             thread_id_in_group);
  store_accumulator_fragment(problem, acc1, c, row0, col0 + kMmaTileN,
                             group_id, thread_id_in_group);
  store_accumulator_fragment(problem, acc2, c, row0, col0 + 2 * kMmaTileN,
                             group_id, thread_id_in_group);
  store_accumulator_fragment(problem, acc3, c, row0, col0 + 3 * kMmaTileN,
                             group_id, thread_id_in_group);
}

}  // namespace

void launch_mma_sync_tf32_pipeline(const GemmProblem& problem,
                                   const float* a,
                                   const float* b,
                                   float* c,
                                   cudaStream_t stream) {
  if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
    throw std::invalid_argument("GEMM dimensions must be positive");
  }

  const dim3 block(kThreadsPerBlock);
  const dim3 grid((problem.n + kBlockTileN - 1) / kBlockTileN,
                  (problem.m + kBlockTileM - 1) / kBlockTileM);

  mma_sync_tf32_pipeline_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace gemm
