#include "gemm/kernels.cuh"

#include <stdexcept>
#include <string>

namespace gemm {
namespace {

    constexpr int kBlockRows = 8;
    constexpr int kBlockCols = 8;
    constexpr int kTileM = 16;
    constexpr int kTileN = 16;
    constexpr int kTileK = 16;

    // 学习版 shared memory kernel：不做 K 维度 tile。
    //
    // 每个 block 负责 C 的一个 row/col 矩形区域：
    //   rows = [block_row_begin, block_row_end)
    //   cols = [block_col_begin, block_col_end)
    //
    // block 内所有线程协作把这些 row 对应的整段 A(row, 0:K)，以及这些 col
    // 对应的整段 B(0:K, col) 搬到 shared memory，然后每个线程再从 shared memory
    // 里计算自己的 C(row, col)。
    //
    // 注意：这不是高性能 GEMM 写法，因为 shared memory 用量会随着 K 线性增长：
    //   (block_rows * K + K * block_cols) * sizeof(float)
    // 真正高性能版本后续会沿 K 维度做 tile，这里故意先不做，方便理解 shared memory。
    __global__ void shared_tiled_skeleton_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        extern __shared__ float shared[];

        const int block_row_begin = blockIdx.y * blockDim.y;
        const int block_col_begin = blockIdx.x * blockDim.x;
        const int block_row_limit = block_row_begin + static_cast<int>(blockDim.y);
        const int block_col_limit = block_col_begin + static_cast<int>(blockDim.x);
        const int block_row_end = block_row_limit < problem.m ? block_row_limit : problem.m;
        const int block_col_end = block_col_limit < problem.n ? block_col_limit : problem.n;
        const int active_rows = block_row_end - block_row_begin;
        const int active_cols = block_col_end - block_col_begin;

        float* shared_a = shared;
        float* shared_b = shared_a + active_rows * problem.k;

        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int threads_per_block = blockDim.x * blockDim.y;

        // 1. block 内线程协作加载当前 block 负责的 A 行。
        // shared_a 的形状是 active_rows x K，row-major。
        // tid是blk内部线程编号，从0开始；idx是当前线程负责的元素编号，范围是[0, active_rows * K)，每个线程负责若干个元素。
        for (int idx = tid; idx < active_rows * problem.k; idx += threads_per_block) {
            const int local_row = idx / problem.k;
            const int kk = idx % problem.k;
            const int global_row = block_row_begin + local_row;
            shared_a[local_row * problem.k + kk] = a[global_row * problem.k + kk];
        }

        // 2. block 内线程协作加载当前 block 负责的 B 列。
        // shared_b 的形状是 K x active_cols，row-major。
        for (int idx = tid; idx < problem.k * active_cols; idx += threads_per_block) {
            const int kk = idx / active_cols;
            const int local_col = idx % active_cols;
            const int global_col = block_col_begin + local_col;
            shared_b[kk * active_cols + local_col] = b[kk * problem.n + global_col];
        }

        __syncthreads();

        const int local_row = threadIdx.y;
        const int local_col = threadIdx.x;
        const int row = block_row_begin + local_row;
        const int col = block_col_begin + local_col;

        if (local_row >= active_rows || local_col >= active_cols) {
            return;
        }

        float acc = 0.0f;
        for (int kk = 0; kk < problem.k; ++kk) {
            acc += shared_a[local_row * problem.k + kk] * shared_b[kk * active_cols + local_col];
        }

        const int offset = row * problem.n + col;
        c[offset] = problem.alpha * acc + problem.beta * c[offset];
    }

    // 基础 K-tiled shared memory GEMM。
    //
    // 每个 block 负责 C 的一个 16x16 tile。这里沿 K 维度分段：
    //   A tile: 16 x 16
    //   B tile: 16 x 16
    //
    // 每轮只把一个小 tile 搬进 shared memory，计算一段 partial sum，
    // 然后进入下一个 K tile。这个版本仍是教学版：每个线程只算一个 C 元素。
    __global__ void shared_k_tiled_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        __shared__ float shared_a[kTileM][kTileK];
        __shared__ float shared_b[kTileK][kTileN];

        const int local_row = threadIdx.y;
        const int local_col = threadIdx.x;
        const int row = blockIdx.y * kTileM + local_row;
        const int col = blockIdx.x * kTileN + local_col;

        float acc = 0.0f;

        for (int k0 = 0; k0 < problem.k; k0 += kTileK) {
            const int a_col = k0 + local_col;
            const int b_row = k0 + local_row;

            if (row < problem.m && a_col < problem.k) {
                shared_a[local_row][local_col] = a[row * problem.k + a_col];
            } else {
                shared_a[local_row][local_col] = 0.0f;
            }

            if (b_row < problem.k && col < problem.n) {
                shared_b[local_row][local_col] = b[b_row * problem.n + col];
            } else {
                shared_b[local_row][local_col] = 0.0f;
            }

            __syncthreads();

            for (int kk = 0; kk < kTileK; ++kk) {
                acc += shared_a[local_row][kk] * shared_b[kk][local_col];
            }

            // 等所有线程都用完当前 shared tile，再进入下一轮覆盖 shared memory。
            __syncthreads();
        }

        if (row < problem.m && col < problem.n) {
            const int offset = row * problem.n + col;
            c[offset] = problem.alpha * acc + problem.beta * c[offset];
        }
    }

} // namespace

void launch_shared_tiled_skeleton(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    const dim3 block(kBlockCols, kBlockRows);
    const dim3 grid((problem.n + block.x - 1) / block.x,
        (problem.m + block.y - 1) / block.y);

    const std::size_t shared_bytes = (static_cast<std::size_t>(block.y) * problem.k + static_cast<std::size_t>(problem.k) * block.x) * sizeof(float);

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    int max_shared_bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_shared_bytes,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        device));

    if (shared_bytes > static_cast<std::size_t>(max_shared_bytes)) {
        throw std::invalid_argument(
            "shared_tiled_skeleton requires " + std::to_string(shared_bytes) + " bytes of shared memory, but this GPU allows only " + std::to_string(max_shared_bytes) + " bytes per block. This learning kernel does not tile K; use a smaller "
                                                                                                                                                                         "K or implement K-tiling next.");
    }

    CUDA_CHECK(cudaFuncSetAttribute(
        shared_tiled_skeleton_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));

    shared_tiled_skeleton_kernel<<<grid, block, shared_bytes, stream>>>(problem, a,
        b, c);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shared_k_tiled(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    const dim3 block(kTileN, kTileM);
    const dim3 grid((problem.n + kTileN - 1) / kTileN,
        (problem.m + kTileM - 1) / kTileM);
    shared_k_tiled_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gemm
