#include "gemm/kernels.cuh"

#include <mma.h>

#include <stdexcept>

namespace gemm {
namespace {

    // 这是 Tensor Core 路线的第一个学习版 kernel。
    //
    // 当前目标不是一上来追求极致性能，而是先跑通 WMMA/TF32 的基本结构：
    //   1. 一个 CUDA block 放 8 个 warp，也就是 256 个线程。
    //   2. 每个 warp 负责计算一个 16x16 的 C tile。
    //   3. 整个 block 覆盖 4x2 个 WMMA tile，也就是 64x32 的 C 输出块。
    //   4. K 方向每次用一个 16x16x8 的 WMMA 指令 tile。
    //
    // 当前版本已经加入普通同步 shared memory staging：
    //   - 整个 block 协作加载 A[64x8] 和 B[8x32]。
    //   - 8 个 warp 再从 shared memory 中读取自己的 A/B fragment。
    //
    // 后续优化会逐步加入：
    //   - cp.async + Tensor Core pipeline。
    //   - 一个 warp 计算多个 WMMA tile，提高数据复用。
    constexpr int kWmmaTileM = 16;
    constexpr int kWmmaTileN = 16;
    constexpr int kWmmaTileK = 8;
    constexpr int kWarpSize = 32;
    constexpr int kBlockWmmaRows = 4;
    constexpr int kBlockWmmaCols = 2;
    constexpr int kWarpsPerBlock = kBlockWmmaRows * kBlockWmmaCols;
    constexpr int kBlockTileM = kBlockWmmaRows * kWmmaTileM;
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

        // 8 个 warp 被排成 4 rows x 2 cols 的 WMMA tile 网格。
        // 每个 warp 负责其中一个 16x16 C tile。
        const int warp_tile_row = warp_id / kBlockWmmaCols;
        const int warp_tile_col = warp_id % kBlockWmmaCols;

        // 当前 block 覆盖一个 64x32 C tile。
        // 当前 warp 负责这个 block tile 内部的一个 16x16 子 tile。
        const int block_row0 = blockIdx.y * kBlockTileM;
        const int block_col0 = blockIdx.x * kBlockTileN;

        // 当前warp负责的 16x16 C tile 的左上角坐标。
        const int row0 = block_row0 + warp_tile_row * kWmmaTileM;
        const int col0 = block_col0 + warp_tile_col * kWmmaTileN;

        // 每轮 K tile，整个 block 共同使用这一份 shared A/B：
        //   shared_a: 64 x 8，对应 A[block_row0 : block_row0+64, k0 : k0+8]
        //   shared_b: 8 x 32，对应 B[k0 : k0+8, block_col0 : block_col0+32]
        //
        // 同一行的两个 warp 会复用相同的 A 子 tile；同一列的四个 warp 会复用
        // 相同的 B 子 tile。这就是这一步 shared memory staging 的核心价值。
        __shared__ __align__(16) float shared_a[kBlockTileM][kWmmaTileK];
        __shared__ __align__(16) float shared_b[kWmmaTileK][kBlockTileN];

        // 每个 warp 都需要一个 16x16 的临时 shared tile，用来暂存 WMMA accumulator。
        // 不同 warp 写不同区域，所以 warp 之间不需要为了这个 shared buffer 做同步。
        __shared__ float c_tiles[kWarpsPerBlock][kWmmaTileM * kWmmaTileN];
        float* c_tile = c_tiles[warp_id];

        // 只有整个 64x32 block tile 都完整时才走 shared-memory WMMA 路径。
        // 原因是 WMMA 路径里有 __syncthreads()；如果边界处只有部分 warp 走
        // fallback、部分 warp 继续进入同步点，就会死锁。
        // 因此边界 block 和 K tail 暂时让所有 warp 都走 fallback。
        const bool full_block_tile = block_row0 + kBlockTileM <= problem.m
            && block_col0 + kBlockTileN <= problem.n
            && problem.k % kWmmaTileK == 0;

        if (!full_block_tile) {
            compute_fallback_tile(problem, a, b, c, row0, col0, lane);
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
            b_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
            kWmmaTileM,
            kWmmaTileN,
            kWmmaTileK,
            float>
            acc_frag;

        // accumulator 初始为 0，对应 C tile 的 partial sum。
        nvcuda::wmma::fill_fragment(acc_frag, 0.0f);

        for (int k0 = 0; k0 < problem.k; k0 += kWmmaTileK) {
            const int tid = threadIdx.x;
            const int threads_per_block = blockDim.x;

            // 1. 整个 block 协作把当前 K tile 的 A 数据搬到 shared_a。
            // shared_a 覆盖 64 行 x 8 个 K 元素，共 512 个 float。
            for (int idx = tid; idx < kBlockTileM * kWmmaTileK; idx += threads_per_block) {
                const int local_row = idx / kWmmaTileK;
                const int local_k = idx % kWmmaTileK;
                shared_a[local_row][local_k] =
                    a[(block_row0 + local_row) * problem.k + k0 + local_k];
            }

            // 2. 整个 block 协作把当前 K tile 的 B 数据搬到 shared_b。
            // shared_b 覆盖 8 个 K 元素 x 32 列，共 256 个 float。
            for (int idx = tid; idx < kWmmaTileK * kBlockTileN; idx += threads_per_block) {
                const int local_k = idx / kBlockTileN;
                const int local_col = idx % kBlockTileN;
                shared_b[local_k][local_col] =
                    b[(k0 + local_k) * problem.n + block_col0 + local_col];
            }

            // 等待整个 block 都把 A/B 当前 tile 搬进 shared memory。
            __syncthreads();

            // 当前 warp 只从 shared_a/shared_b 中取自己负责的 16x8 / 8x16 子 tile。
            // A 子 tile 行偏移由 warp_tile_row 决定，B 子 tile 列偏移由 warp_tile_col 决定。
            const float* a_tile = &shared_a[warp_tile_row * kWmmaTileM][0];
            const float* b_tile = &shared_b[0][warp_tile_col * kWmmaTileN];

            // load_matrix_sync 是 warp 协作 load。虽然看起来每个线程都调用，
            // 但它的语义是整个 warp 一起把矩阵 tile 装进 fragment。
            // 这里的 leading dimension 已经变成 shared memory tile 的行跨度：
            //   shared_a 每行 8 个 float，所以 lda = kWmmaTileK。
            //   shared_b 每行 32 个 float，所以 ldb = kBlockTileN。
            nvcuda::wmma::load_matrix_sync(a_frag, a_tile, kWmmaTileK);
            nvcuda::wmma::load_matrix_sync(b_frag, b_tile, kBlockTileN);

            // TF32 Tensor Core 会以 TF32 精度使用输入。这里显式把 FP32 输入
            // round 到 TF32，方便和 cuBLAS TF32 baseline 保持同一精度口径。
            for (int idx = 0; idx < a_frag.num_elements; ++idx) {
                a_frag.x[idx] = nvcuda::wmma::__float_to_tf32(a_frag.x[idx]);
            }
            for (int idx = 0; idx < b_frag.num_elements; ++idx) {
                b_frag.x[idx] = nvcuda::wmma::__float_to_tf32(b_frag.x[idx]);
            }

            // mma_sync 对应一次 Tensor Core 矩阵乘累加：
            //   acc_frag += a_frag * b_frag
            nvcuda::wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

            // 防止有些 warp 进入下一轮 k0 后提前覆盖 shared_a/shared_b，
            // 而其他 warp 还没完成本轮从 shared 到 fragment 的读取和 mma。
            __syncthreads();
        }

        // WMMA accumulator 不能直接逐元素访问做 alpha/beta epilogue。
        // 这里先把 16x16 accumulator 存到 shared memory，再由 warp 内线程写回 global C。
        nvcuda::wmma::store_matrix_sync(c_tile, acc_frag, kWmmaTileN,
            nvcuda::wmma::mem_row_major);
        __syncwarp();

        for (int idx = lane; idx < kWmmaTileM * kWmmaTileN; idx += kWarpSize) {
            const int local_row = idx / kWmmaTileN;
            const int local_col = idx % kWmmaTileN;
            const int row = row0 + local_row;
            const int col = col0 + local_col;
            const int offset = row * problem.n + col;

            c[offset] = problem.alpha * c_tile[idx] + problem.beta * c[offset];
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

    // 一个 block 有 8 个 warp，覆盖 64x32 的 C 输出块。
    const dim3 block(kWarpsPerBlock * kWarpSize);
    const dim3 grid((problem.n + kBlockTileN - 1) / kBlockTileN,
        (problem.m + kBlockTileM - 1) / kBlockTileM);

    wmma_tf32_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gemm
