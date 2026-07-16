#include "gemm/kernels.cuh"

#include <mma.h>

#include <stdexcept>

namespace gemm {
namespace {

    // 这是 Tensor Core 路线的第一个学习版 kernel。
    //
    // 当前目标不是一上来追求极致性能，而是先跑通 WMMA/TF32 的基本结构：
    //   1. 一个 CUDA block 放 8 个 warp，也就是 256 个线程。
    //   2. 每个 warp 负责计算横向相邻的两个 16x16 C tile。
    //   3. 整个 block 覆盖 4x4 个 WMMA tile，也就是 64x64 的 C 输出块。
    //   4. K 方向每次用一个 16x16x8 的 WMMA 指令 tile。
    //   5. 每个 block 每轮把 K=32 的 A/B stage 搬到 shared memory，再在 shared
    //      里连续执行 4 个 WMMA K tile。
    //
    // 后续优化会逐步加入：
    //   - 更合理的 shared memory staging。
    //   - cp.async + Tensor Core pipeline。
    //   - 一个 warp 计算多个 WMMA tile，提高数据复用。
    constexpr int kWmmaTileM = 16;
    constexpr int kWmmaTileN = 16;
    constexpr int kWmmaTileK = 8;
    constexpr int kKUnroll = 4;
    constexpr int kStageK = kKUnroll * kWmmaTileK;
    constexpr int kVecWidth = 4;
    constexpr int kWarpSize = 32;
    constexpr int kBlockWmmaRows = 4;
    constexpr int kBlockWmmaCols = 2;
    constexpr int kWarpWmmaCols = 2;
    constexpr int kWarpsPerBlock = kBlockWmmaRows * kBlockWmmaCols;
    constexpr int kBlockTileM = kBlockWmmaRows * kWmmaTileM;
    constexpr int kBlockTileN = kBlockWmmaCols * kWarpWmmaCols * kWmmaTileN;

    // 边界 fallback：当 C tile 不完整，或者 K 不是 8 的倍数时，先用普通 FP32 标量
    // 计算保证 correctness。这样这个学习版 kernel 可以直接接入现有 correctness 测试。
    __device__ void compute_fallback_tile(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        int row0,
        int col0,
        int lane)
    {
        // 一个 16x16 tile 有 256 个 C 元素。这里每个 warp 独立处理自己的 tile，
        // 所以用 lane + 32 stride 让 32 个 lane 分摊写回。
        for (int idx = lane; idx < kWmmaTileM * kWmmaTileN; idx += kWarpSize) {
            const int local_row = idx / kWmmaTileN;
            const int local_col = idx % kWmmaTileN;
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

    __global__ void wmma_tf32_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        // 这个 block 里有 8 个 warp。
        // warp_id 表示当前线程属于 block 内第几个 warp，范围是 [0, 8)。
        // lane 表示当前线程在自己的 warp 内编号，范围是 [0, 32)。
        const int warp_id = threadIdx.x / kWarpSize;
        const int lane = threadIdx.x % kWarpSize;

        if (warp_id >= kWarpsPerBlock) {
            return;
        }

        // 8 个 warp 被排成 4 rows x 2 cols 的 warp 网格。
        // 每个 warp 负责其中一个 16x32 C tile，也就是两个 16x16 WMMA tile。
        const int warp_tile_row = warp_id / kBlockWmmaCols;
        const int warp_tile_col = warp_id % kBlockWmmaCols;

        // 当前 block 覆盖一个 64x64 C tile。
        // 当前 warp 负责这个 block tile 内部的一个 16x32 子 tile。
        const int block_row0 = blockIdx.y * kBlockTileM;
        const int block_col0 = blockIdx.x * kBlockTileN;

        // 当前 warp 负责的 16x32 C tile 的左上角坐标。
        const int row0 = block_row0 + warp_tile_row * kWmmaTileM;
        const int col0 = block_col0 + warp_tile_col * kWarpWmmaCols * kWmmaTileN;

        // 这个版本带 block-level synchronization，所以必须让整个 block 统一进入
        // shared staging 路径。边界 block 或 K 不能整除 stage 时，整个 block 都走 fallback。
        const bool full_block = block_row0 + kBlockTileM <= problem.m
            && block_col0 + kBlockTileN <= problem.n
            && problem.k % kStageK == 0;

        if (!full_block) {
            compute_fallback_tile(problem, a, b, c, row0, col0, lane);
            compute_fallback_tile(problem, a, b, c, row0, col0 + kWmmaTileN, lane);
            return;
        }

        // WMMA fragment 是 warp 级别的“矩阵寄存器片段”。
        // matrix_a / matrix_b 表示 Tensor Core 输入矩阵，accumulator 表示累加器。
        //
        // TF32 的 WMMA tile 形状是 m16n16k8：
        //   A fragment: 16 x 8
        //   B fragment: 8 x 16
        //   C fragment: 16 x 16
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            nvcuda::wmma::precision::tf32,
            nvcuda::wmma::row_major>
            a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            nvcuda::wmma::precision::tf32,
            nvcuda::wmma::row_major>
            b_frag0;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            nvcuda::wmma::precision::tf32,
            nvcuda::wmma::row_major>
            b_frag1;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            float>
            acc_frag0;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            float>
            acc_frag1;

        // 两个 accumulator 分别对应当前 warp 负责的左/右两个 16x16 C tile。
        nvcuda::wmma::fill_fragment(acc_frag0, 0.0f);
        nvcuda::wmma::fill_fragment(acc_frag1, 0.0f);

        // 当前 block 覆盖 64x64 的 C tile。每个 K stage 先由整个 block 协作加载：
        //   shared_a: A[block_row0 : block_row0 + 64, k0 : k0 + 32]
        //   shared_b: B[k0 : k0 + 32, block_col0 : block_col0 + 64]
        // 然后每个 warp 从 shared 中读取自己的 16x8 A fragment 和两个 8x16 B fragment。
        __shared__ float shared_a[kBlockTileM][kStageK];
        __shared__ float shared_b[kStageK][kBlockTileN];
        const int tid = threadIdx.x;
        const int threads_per_block = blockDim.x;

        for (int k0 = 0; k0 < problem.k; k0 += kStageK) {
            // A stage 每行有 32 个 float，也就是 8 个 float4。
            // 每个 copy 任务搬同一行上连续 4 个 K 元素。
            constexpr int kAVectorsPerRow = kStageK / kVecWidth;
            for (int vec_idx = tid; vec_idx < kBlockTileM * kAVectorsPerRow;
                 vec_idx += threads_per_block) {
                const int local_row = vec_idx / kAVectorsPerRow;
                const int local_k = (vec_idx % kAVectorsPerRow) * kVecWidth;
                const int global_offset = (block_row0 + local_row) * problem.k
                    + k0 + local_k;

                if (global_offset % kVecWidth == 0) {
                    const float4 value =
                        *reinterpret_cast<const float4*>(&a[global_offset]);
                    shared_a[local_row][local_k + 0] = value.x;
                    shared_a[local_row][local_k + 1] = value.y;
                    shared_a[local_row][local_k + 2] = value.z;
                    shared_a[local_row][local_k + 3] = value.w;
                } else {
                    for (int lane = 0; lane < kVecWidth; ++lane) {
                        shared_a[local_row][local_k + lane] =
                            a[global_offset + lane];
                    }
                }
            }

            // B stage 每行有 64 个 float，也就是 16 个 float4。
            // 每个 copy 任务搬同一 K 行上连续 4 个列元素。
            constexpr int kBVectorsPerRow = kBlockTileN / kVecWidth;
            for (int vec_idx = tid; vec_idx < kStageK * kBVectorsPerRow;
                 vec_idx += threads_per_block) {
                const int local_k = vec_idx / kBVectorsPerRow;
                const int local_col = (vec_idx % kBVectorsPerRow) * kVecWidth;
                const int global_offset = (k0 + local_k) * problem.n
                    + block_col0 + local_col;

                if (global_offset % kVecWidth == 0) {
                    const float4 value =
                        *reinterpret_cast<const float4*>(&b[global_offset]);
                    shared_b[local_k][local_col + 0] = value.x;
                    shared_b[local_k][local_col + 1] = value.y;
                    shared_b[local_k][local_col + 2] = value.z;
                    shared_b[local_k][local_col + 3] = value.w;
                } else {
                    for (int lane = 0; lane < kVecWidth; ++lane) {
                        shared_b[local_k][local_col + lane] =
                            b[global_offset + lane];
                    }
                }
            }

            __syncthreads();

            // K stage=32 内部正好包含 4 个 m16n16k8 WMMA tile。
#pragma unroll
            for (int unroll_idx = 0; unroll_idx < kKUnroll; ++unroll_idx) {
                const int local_k = unroll_idx * kWmmaTileK;

                // A fragment 取当前 warp 的 16 行和当前 K stage 内的 8 列。
                // B fragment 取当前 warp 左/右两个 16 列输出 tile 对应的两块 8x16。
                const float* a_tile =
                    &shared_a[warp_tile_row * kWmmaTileM][local_k];
                const float* b_tile0 =
                    &shared_b[local_k][warp_tile_col * kWarpWmmaCols * kWmmaTileN];
                const float* b_tile1 = b_tile0 + kWmmaTileN;

                // load_matrix_sync 是 warp 协作 load。虽然看起来每个线程都调用，
                // 但它的语义是整个 warp 一起把矩阵 tile 装进 fragment。
                nvcuda::wmma::load_matrix_sync(a_frag, a_tile, kStageK);
                nvcuda::wmma::load_matrix_sync(b_frag0, b_tile0, kBlockTileN);
                nvcuda::wmma::load_matrix_sync(b_frag1, b_tile1, kBlockTileN);

                // TF32 Tensor Core 会以 TF32 精度使用输入。这里显式把 FP32 输入
                // round 到 TF32，方便和 cuBLAS TF32 baseline 保持同一精度口径。
                for (int idx = 0; idx < a_frag.num_elements; ++idx) {
                    a_frag.x[idx] = nvcuda::wmma::__float_to_tf32(a_frag.x[idx]);
                }
                for (int idx = 0; idx < b_frag0.num_elements; ++idx) {
                    b_frag0.x[idx] = nvcuda::wmma::__float_to_tf32(b_frag0.x[idx]);
                }
                for (int idx = 0; idx < b_frag1.num_elements; ++idx) {
                    b_frag1.x[idx] = nvcuda::wmma::__float_to_tf32(b_frag1.x[idx]);
                }

                // 当前 warp 复用同一个 A fragment，分别更新左右两个 C tile。
                nvcuda::wmma::mma_sync(acc_frag0, a_frag, b_frag0, acc_frag0);
                nvcuda::wmma::mma_sync(acc_frag1, a_frag, b_frag1, acc_frag1);
            }

            // 等所有 warp 都用完当前 shared stage，再进入下一轮覆盖 shared memory。
            __syncthreads();
        }

        // Benchmark 默认 alpha=1, beta=0。这种情况下不需要把 accumulator
        // 先落到 shared memory 再做逐元素 epilogue，可以直接写回 global C。
        if (problem.alpha == 1.0f && problem.beta == 0.0f) {
            nvcuda::wmma::store_matrix_sync(c + row0 * problem.n + col0,
                acc_frag0, problem.n, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(c + row0 * problem.n + col0 + kWmmaTileN,
                acc_frag1, problem.n, nvcuda::wmma::mem_row_major);
            return;
        }

        // WMMA accumulator 不能直接逐元素访问做 alpha/beta epilogue。
        // 这里先把两个 16x16 accumulator 存到 shared memory，再由 warp 内线程写回 global C。
        // 不同 warp 写不同区域，所以 warp 之间不需要为了这个 shared buffer 做同步。
        extern __shared__ float c_tiles[];
        float* c_tile0 = c_tiles
            + (warp_id * kWarpWmmaCols) * kWmmaTileM * kWmmaTileN;
        float* c_tile1 = c_tile0 + kWmmaTileM * kWmmaTileN;
        nvcuda::wmma::store_matrix_sync(c_tile0, acc_frag0, kWmmaTileN,
            nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(c_tile1, acc_frag1, kWmmaTileN,
            nvcuda::wmma::mem_row_major);
        __syncwarp();

        for (int idx = lane; idx < kWarpWmmaCols * kWmmaTileM * kWmmaTileN; idx += kWarpSize) {
            const int tile_col = idx / (kWmmaTileM * kWmmaTileN);
            const int tile_idx = idx % (kWmmaTileM * kWmmaTileN);
            const int local_row = tile_idx / kWmmaTileN;
            const int local_col = tile_idx % kWmmaTileN;
            const int row = row0 + local_row;
            const int col = col0 + tile_col * kWmmaTileN + local_col;
            const int offset = row * problem.n + col;

            const float* c_tile = c_tiles
                + (warp_id * kWarpWmmaCols + tile_col) * kWmmaTileM * kWmmaTileN;
            c[offset] = problem.alpha * c_tile[tile_idx] + problem.beta * c[offset];
        }
    }

} // namespace

void launch_wmma_tf32(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    // 一个 block 有 8 个 warp，覆盖 64x64 的 C 输出块。
    const dim3 block(kWarpsPerBlock * kWarpSize);
    const dim3 grid((problem.n + kBlockTileN - 1) / kBlockTileN,
        (problem.m + kBlockTileM - 1) / kBlockTileM);

    const std::size_t shared_bytes =
        (problem.alpha == 1.0f && problem.beta == 0.0f)
        ? 0
        : static_cast<std::size_t>(kWarpsPerBlock) * kWarpWmmaCols
            * kWmmaTileM * kWmmaTileN * sizeof(float);

    wmma_tf32_kernel<<<grid, block, shared_bytes, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gemm
