#include "gemm/kernels.cuh"

#include <mma.h>

#include <stdexcept>

namespace gemm {
namespace {

    // 这是 Tensor Core 路线的第一个学习版 kernel。
    //
    // 当前目标不是一上来追求极致性能，而是先跑通 WMMA/TF32 的基本结构：
    //   1. 一个 CUDA block 放 8 个 warp，也就是 256 个线程。
    //   2. 每个 warp 负责计算纵向相邻的两个 16x16 C tile。
    //   3. 整个 block 覆盖 8x2 个 WMMA tile，也就是 128x32 的 C 输出块。
    //   4. K 方向每次用一个 16x16x8 的 WMMA 指令 tile。
    //
    // 后续优化会逐步加入：
    //   - 更合理的 shared memory staging。
    //   - cp.async + Tensor Core pipeline。
    //   - 一个 warp 计算多个 WMMA tile，提高数据复用。
    constexpr int kWmmaTileM = 16;
    constexpr int kWmmaTileN = 16;
    constexpr int kWmmaTileK = 8;
    constexpr int kWarpSize = 32;
    constexpr int kBlockWmmaRows = 4;
    constexpr int kBlockWmmaCols = 2;
    constexpr int kWarpWmmaRows = 2;
    constexpr int kWarpsPerBlock = kBlockWmmaRows * kBlockWmmaCols;
    constexpr int kBlockTileM = kBlockWmmaRows * kWarpWmmaRows * kWmmaTileM;
    constexpr int kBlockTileN = kBlockWmmaCols * kWmmaTileN;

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
        // 每个 warp 负责其中一个 32x16 C tile，也就是两个 16x16 WMMA tile。
        const int warp_tile_row = warp_id / kBlockWmmaCols;
        const int warp_tile_col = warp_id % kBlockWmmaCols;

        // 当前 block 覆盖一个 128x32 C tile。
        // 当前 warp 负责这个 block tile 内部的一个 32x16 子 tile。
        const int block_row0 = blockIdx.y * kBlockTileM;
        const int block_col0 = blockIdx.x * kBlockTileN;

        // 当前 warp 负责的 32x16 C tile 的左上角坐标。
        const int row0 = block_row0 + warp_tile_row * kWarpWmmaRows * kWmmaTileM;
        const int col0 = block_col0 + warp_tile_col * kWmmaTileN;

        // 先只让完整 32x16 warp tile 走 WMMA。边界 tile 和 K tail 后面再单独优化。
        const bool full_tile = row0 + kWarpWmmaRows * kWmmaTileM <= problem.m
            && col0 + kWmmaTileN <= problem.n
            && problem.k % kWmmaTileK == 0;

        if (!full_tile) {
            compute_fallback_tile(problem, a, b, c, row0, col0, lane);
            compute_fallback_tile(problem, a, b, c, row0 + kWmmaTileM, col0, lane);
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
            a_frag0;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            nvcuda::wmma::precision::tf32,
            nvcuda::wmma::row_major>
            a_frag1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            nvcuda::wmma::precision::tf32,
            nvcuda::wmma::row_major>
            b_frag;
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

        // 两个 accumulator 分别对应当前 warp 负责的上/下两个 16x16 C tile。
        nvcuda::wmma::fill_fragment(acc_frag0, 0.0f);
        nvcuda::wmma::fill_fragment(acc_frag1, 0.0f);

        for (int k0 = 0; k0 < problem.k; k0 += kWmmaTileK) {
            // A/B 都是 row-major 存储：
            //   A tile 起点分别是 A[row0, k0] 和 A[row0 + 16, k0]。
            //   B tile 起点是 B[k0, col0]，leading dimension 是 problem.n。
            // 一个 warp 纵向计算两个 C tile，所以 B fragment 只需要加载一次。
            const float* a_tile0 = a + row0 * problem.k + k0;
            const float* a_tile1 = a_tile0 + kWmmaTileM * problem.k;
            const float* b_tile = b + k0 * problem.n + col0;

            // load_matrix_sync 是 warp 协作 load。虽然看起来每个线程都调用，
            // 但它的语义是整个 warp 一起把矩阵 tile 装进 fragment。
            nvcuda::wmma::load_matrix_sync(a_frag0, a_tile0, problem.k);
            nvcuda::wmma::load_matrix_sync(a_frag1, a_tile1, problem.k);
            nvcuda::wmma::load_matrix_sync(b_frag, b_tile, problem.n);

            // TF32 Tensor Core 会以 TF32 精度使用输入。这里显式把 FP32 输入
            // round 到 TF32，方便和 cuBLAS TF32 baseline 保持同一精度口径。
            for (int idx = 0; idx < a_frag0.num_elements; ++idx) {
                a_frag0.x[idx] = nvcuda::wmma::__float_to_tf32(a_frag0.x[idx]);
            }
            for (int idx = 0; idx < a_frag1.num_elements; ++idx) {
                a_frag1.x[idx] = nvcuda::wmma::__float_to_tf32(a_frag1.x[idx]);
            }
            for (int idx = 0; idx < b_frag.num_elements; ++idx) {
                b_frag.x[idx] = nvcuda::wmma::__float_to_tf32(b_frag.x[idx]);
            }

            // 当前 warp 复用同一个 B fragment，分别更新上下两个 C tile。
            nvcuda::wmma::mma_sync(acc_frag0, a_frag0, b_frag, acc_frag0);
            nvcuda::wmma::mma_sync(acc_frag1, a_frag1, b_frag, acc_frag1);
        }

        // WMMA accumulator 不能直接逐元素访问做 alpha/beta epilogue。
        // 这里先把两个 16x16 accumulator 存到 shared memory，再由 warp 内线程写回 global C。
        // 不同 warp 写不同区域，所以 warp 之间不需要为了这个 shared buffer 做同步。
        __shared__ float c_tiles[kWarpsPerBlock][kWarpWmmaRows][kWmmaTileM * kWmmaTileN];
        nvcuda::wmma::store_matrix_sync(c_tiles[warp_id][0], acc_frag0, kWmmaTileN,
            nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(c_tiles[warp_id][1], acc_frag1, kWmmaTileN,
            nvcuda::wmma::mem_row_major);
        __syncwarp();

        for (int idx = lane; idx < kWarpWmmaRows * kWmmaTileM * kWmmaTileN; idx += kWarpSize) {
            const int tile_row = idx / (kWmmaTileM * kWmmaTileN);
            const int tile_idx = idx % (kWmmaTileM * kWmmaTileN);
            const int local_row = tile_idx / kWmmaTileN;
            const int local_col = tile_idx % kWmmaTileN;
            const int row = row0 + tile_row * kWmmaTileM + local_row;
            const int col = col0 + local_col;
            const int offset = row * problem.n + col;

            c[offset] = problem.alpha * c_tiles[warp_id][tile_row][tile_idx]
                + problem.beta * c[offset];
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

    // 一个 block 有 8 个 warp，覆盖 128x32 的 C 输出块。
    const dim3 block(kWarpsPerBlock * kWarpSize);
    const dim3 grid((problem.n + kBlockTileN - 1) / kBlockTileN,
        (problem.m + kBlockTileM - 1) / kBlockTileM);

    wmma_tf32_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gemm
