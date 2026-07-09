#include "gemm/kernels.cuh"

#include <stdexcept>
#include <string>

namespace gemm {
namespace {

    // no-tile shared memory 学习版使用的 CUDA block 形状。
    // 这个版本每个线程仍然只计算 1 个 C 元素，所以 block 覆盖 8x8 个输出。
    constexpr int kBlockRows = 8;
    constexpr int kBlockCols = 8;

    // shared_k_tiled 使用的 CUDA block 形状。
    // 在 shared_k_tiled 中，每个线程计算 1 个 C 元素，因此 blockDim.y/x
    // 同时也是这个 block 覆盖的 C 输出行数/列数。
    constexpr int kSharedKBlockRows = 16;
    constexpr int kSharedKBlockCols = 16;

    // shared_thread_tiled 覆盖的 C 输出块大小。
    // 注意这里不是 CUDA blockDim；thread tiling 后，一个线程会计算多个输出元素，
    // 所以 C 输出块大小和线程块大小不再相等。
    constexpr int kOutputBlockRows = 32;
    constexpr int kOutputBlockCols = 32;

    // shared_k_tiled 的 K 方向 tile 大小。
    // 这个教学版要求 blockDim.x == blockDim.y == kSharedKTileK。
    constexpr int kSharedKTileK = 16;

    // shared_thread_tiled 的 K 方向 tile 大小。
    // 当前实验把 K tile 从 16 扩到 32，观察减少同步轮数后的性能变化。
    constexpr int kThreadTileK = 32;

    // 每个线程负责的小 C 输出块大小。
    // kThreadTileM 表示每个线程负责多少行 C，kThreadTileN 表示每个线程负责多少列 C。
    // 当前每个线程计算 2x2 = 4 个 C 元素。
    constexpr int kThreadTileM = 2;
    constexpr int kThreadTileN = 2;

    // shared_thread_tiled 使用的 CUDA block 形状。
    // 例如输出块是 32x32，每个线程算 2x2，那么需要 16x16 个线程。
    constexpr int kThreadBlockRows = kOutputBlockRows / kThreadTileM;
    constexpr int kThreadBlockCols = kOutputBlockCols / kThreadTileN;

    // 只给 shared_thread_tiled_cp_async 使用的实验配置。
    // 保持 block 覆盖 32x32 输出不变，本轮实验把每个线程从 4x2 改成 8x2。
    // 这样线程网格从 8 rows x 16 cols 变成 4 rows x 16 cols，
    // 对应 CUDA blockDim = (16, 4)，降低到 64 threads/2 warps，测试更厚 M 方向 tile 的影响。
    constexpr int kCpAsyncThreadTileM = 8;
    constexpr int kCpAsyncThreadTileN = 2;
    constexpr int kCpAsyncBlockRows = kOutputBlockRows / kCpAsyncThreadTileM;
    constexpr int kCpAsyncBlockCols = kOutputBlockCols / kCpAsyncThreadTileN;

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
    // 每个 block 负责 C 的一个 16x16 输出块。这里真正被 tile 的是 K 维度：
    //   A shared chunk: 16 rows x 16 K
    //   B shared chunk: 16 K x 16 cols
    //
    // 每轮只沿 K 方向搬一个小切片进 shared memory，计算一段 partial sum，
    // 然后进入下一个 K tile。这个版本仍是教学版：每个线程只算一个 C 元素。
    //
    // 重要前提：这个教学版假设 blockDim.x == blockDim.y == kSharedKTileK。
    // 这样 A chunk 和 B chunk 都刚好是 16x16，block 也刚好有 16x16 个线程，
    // 所以每个线程可以简单地加载 1 个 A 元素和 1 个 B 元素。
    // 如果以后修改 blockDim 或 kSharedKTileK，需要改成 shared_thread_tiled_kernel 里那种
    // tid 循环分配的 cooperative loading，否则会漏加载或越界。
    __global__ void shared_k_tiled_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        extern __shared__ float shared[];

        float* shared_a = shared;
        float* shared_b = shared_a + blockDim.y * kSharedKTileK;

        const int local_row = threadIdx.y;
        const int local_col = threadIdx.x;

        // global row/col 是当前线程负责的 C 元素在全局矩阵中的位置。
        const int row = blockIdx.y * blockDim.y + local_row;
        const int col = blockIdx.x * blockDim.x + local_col;

        float acc = 0.0f;

        for (int k0 = 0; k0 < problem.k; k0 += kSharedKTileK) {
            const int a_col = k0 + local_col;
            const int b_row = k0 + local_row;

            if (row < problem.m && a_col < problem.k) {
                shared_a[local_row * kSharedKTileK + local_col] = a[row * problem.k + a_col];
            } else {
                shared_a[local_row * kSharedKTileK + local_col] = 0.0f;
            }

            if (b_row < problem.k && col < problem.n) {
                shared_b[local_row * blockDim.x + local_col] = b[b_row * problem.n + col];
            } else {
                shared_b[local_row * blockDim.x + local_col] = 0.0f;
            }

            __syncthreads();

            for (int kk = 0; kk < kSharedKTileK; ++kk) {
                acc += shared_a[local_row * kSharedKTileK + kk] * shared_b[kk * blockDim.x + local_col];
            }

            // 等所有线程都用完当前 shared tile，再进入下一轮覆盖 shared memory。
            __syncthreads();
        }

        if (row < problem.m && col < problem.n) {
            const int offset = row * problem.n + col;
            c[offset] = problem.alpha * acc + problem.beta * c[offset];
        }
    }

    __device__ __forceinline__ void load_thread_tile_to_shared(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float shared_a[kOutputBlockRows][kThreadTileK],
        float shared_b[kThreadTileK][kOutputBlockCols],
        int k0,
        int block_row,
        int block_col,
        int tid,
        int threads_per_block)
    {
        // A 在 row-major 下沿 K 方向连续，所以每个线程优先用一个 float4
        // 加载同一行上连续 4 个 K 元素。边界或非 16B 对齐时退回标量加载。
        // float4加载
        constexpr int kVecWidth = 4;
        // A tile 是 32x32，每行 32 个 float = 8 个 float4，所以每行有 8 个 vector copy 任务。
        constexpr int kAVectorsPerRow = kThreadTileK / kVecWidth;
        for (int vec_idx = tid; vec_idx < kOutputBlockRows * kAVectorsPerRow; vec_idx += threads_per_block) {
            const int local_row = vec_idx / kAVectorsPerRow;
            const int local_k = (vec_idx % kAVectorsPerRow) * kVecWidth;
            const int global_row = block_row + local_row;
            const int global_k = k0 + local_k;
            const int global_offset = global_row * problem.k + global_k;

            if (global_row < problem.m && global_k + kVecWidth - 1 < problem.k && global_offset % kVecWidth == 0) {
                const float4 value = *reinterpret_cast<const float4*>(&a[global_offset]);
                shared_a[local_row][local_k + 0] = value.x;
                shared_a[local_row][local_k + 1] = value.y;
                shared_a[local_row][local_k + 2] = value.z;
                shared_a[local_row][local_k + 3] = value.w;
            } else {
                for (int lane = 0; lane < kVecWidth; ++lane) {
                    const int global_k_lane = global_k + lane;
                    if (global_row < problem.m && global_k_lane < problem.k) {
                        shared_a[local_row][local_k + lane] = a[global_row * problem.k + global_k_lane];
                    } else {
                        shared_a[local_row][local_k + lane] = 0.0f;
                    }
                }
            }
        }

        // B 在 row-major 下沿 col 方向连续，所以每个线程优先用一个 float4
        // 加载同一 K 行上连续 4 个列元素。边界或非 16B 对齐时退回标量加载。
        constexpr int kBVectorsPerRow = kOutputBlockCols / kVecWidth;
        for (int vec_idx = tid; vec_idx < kThreadTileK * kBVectorsPerRow; vec_idx += threads_per_block) {
            const int local_k = vec_idx / kBVectorsPerRow;
            const int local_col = (vec_idx % kBVectorsPerRow) * kVecWidth;
            const int global_k = k0 + local_k;
            const int global_col = block_col + local_col;
            const int global_offset = global_k * problem.n + global_col;

            if (global_k < problem.k && global_col + kVecWidth - 1 < problem.n && global_offset % kVecWidth == 0) {
                const float4 value = *reinterpret_cast<const float4*>(&b[global_offset]);
                shared_b[local_k][local_col + 0] = value.x;
                shared_b[local_k][local_col + 1] = value.y;
                shared_b[local_k][local_col + 2] = value.z;
                shared_b[local_k][local_col + 3] = value.w;
            } else {
                for (int lane = 0; lane < kVecWidth; ++lane) {
                    const int global_col_lane = global_col + lane;
                    if (global_k < problem.k && global_col_lane < problem.n) {
                        shared_b[local_k][local_col + lane] = b[global_k * problem.n + global_col_lane];
                    } else {
                        shared_b[local_k][local_col + lane] = 0.0f;
                    }
                }
            }
        }
    }

    // 把普通 C++ 指针形式的 shared memory 地址转换成 cp.async 需要的 32-bit shared 地址。
    //
    // 注意：这不是 CUDA runtime/library 里的函数，而是本项目自己写的 helper。
    // cp.async 的 PTX 指令操作数要求 shared memory 地址使用 shared address space，
    // 不能直接把普通 generic pointer 塞进去。因此这里用内联 PTX：
    //   cvta.to.shared.u64  : generic pointer -> shared memory address
    //   cvt.u32.u64        : shared address 通常用 32-bit 形式传给 cp.async
    __device__ __forceinline__ unsigned shared_ptr_to_uint(const void* ptr)
    {
        unsigned addr = 0;
#if defined(__CUDA_ARCH__)
        asm volatile(
            "{ .reg .u64 shared_addr; cvta.to.shared.u64 shared_addr, %1; cvt.u32.u64 %0, shared_addr; }\n"
            : "=r"(addr)
            : "l"(ptr));
#endif
        return addr;
    }

    // 发起一次 16B 的 global -> shared 异步 copy。
    //
    // 这个函数也不是 CUDA 库函数，而是本项目对 PTX 指令 cp.async 的薄封装。
    // 真正执行异步搬运的是下面这条内联 PTX：
    //   cp.async.cg.shared.global [shared_dst], [global_src], 16
    //
    // 含义：
    //   cp.async      : asynchronous copy，线程发起后不用立刻等待数据返回。
    //   .cg           : cache global，主要使用 L2/global cache 路径，适合这类 streaming copy。
    //   shared.global : 从 global memory 拷贝到 shared memory。
    //   16            : 本次 copy 的字节数是 16B，也就是 4 个 float。
    //
    // 使用前提：
    //   - 目标地址必须是 shared memory 地址。
    //   - 源地址来自 global memory。
    //   - 当前代码只在确认 16B 对齐且不越界时调用它。
    //
    // CUDA 生态里有更高层的封装，例如 cuda::pipeline/cuda::memcpy_async 或一些
    // compiler intrinsic；但这里为了学习 cp.async 本身，直接写 PTX 指令。
    __device__ __forceinline__ void cp_async_copy_16b(void* shared_dst,
        const void* global_src)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // cp.async 需要 shared address space 的 32-bit 地址，先做地址转换。
        const unsigned shared_addr = shared_ptr_to_uint(shared_dst);
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(shared_addr), "l"(global_src));
#else
        // 非 sm80+ 架构没有 cp.async；这里保留同步 float4 copy 作为编译 fallback。
        const float4 value = *reinterpret_cast<const float4*>(global_src);
        *reinterpret_cast<float4*>(shared_dst) = value;
#endif
    }

    // 提交当前线程已经发起的一批 cp.async copy。
    //
    // 这不是 CUDA 库函数，而是本项目对 PTX 指令 cp.async.commit_group 的封装。
    // 每个线程可以连续发出多条 cp.async，然后用 commit_group 把它们归为一个 group。
    // 后续 wait_group/wait_all 等待的是这些已经 commit 的 async copy group。
    __device__ __forceinline__ void cp_async_commit_group()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    }

    // 等待当前线程已经 commit 的所有 cp.async group 完成。
    //
    // 这不是 CUDA 库函数，而是本项目对 PTX 指令 cp.async.wait_group 0 的封装。
    // wait_group 0 的意思是：最多允许 0 个已提交 group 继续未完成，也就是全等完。
    //
    // 注意：cp_async_wait_all() 只保证“当前线程发起的 cp.async 数据已经到 shared”。
    // 因为一个 block 内不同线程各自搬不同位置，所以调用方还需要 __syncthreads()，
    // 让所有线程都完成等待，并保证整个 shared tile 对全 block 可见。
    __device__ __forceinline__ void cp_async_wait_all()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
    }

    __device__ __forceinline__ void load_thread_tile_to_shared_cp_async(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float shared_a[kOutputBlockRows][kThreadTileK],
        float shared_b[kThreadTileK][kOutputBlockCols],
        int k0,
        int block_row,
        int block_col,
        int tid,
        int threads_per_block)
    {
        // cp.async 每次搬 16B，也就是 4 个连续 float。
        // A 沿 K 方向连续，B 沿 col 方向连续；边界和非 16B 对齐时退回标量写 shared。
        //
        // 这个 helper 是 block 内每个线程都会执行的 cooperative loading。
        // 调用方传入本轮 K tile 的起点 k0，以及当前 block 覆盖的 C tile 左上角：
        //   block_row = blockIdx.y * 32
        //   block_col = blockIdx.x * 32
        //
        // 对于这一轮 k0，整个 block 需要一起加载：
        //   A tile: A[block_row : block_row + 32, k0 : k0 + 32)
        //           -> shared_a[0 : 32, 0 : 32)
        //   B tile: B[k0 : k0 + 32, block_col : block_col + 32)
        //           -> shared_b[0 : 32, 0 : 32)
        //
        // 加载以 float4/cp.async 16B 为单位分配任务。A/B tile 都是 32x32，
        // 每行 32 个 float = 8 个 float4，所以每个 tile 有 32 * 8 = 256 个
        // vector copy 任务。
        //
        // vec_idx 是“当前 tile 内第几个 float4 任务”。每个线程从自己的 tid 开始，
        // 每隔 threads_per_block 取一个任务：
        //   tid 负责 vec_idx = tid, tid + threads_per_block,
        //                     tid + 2 * threads_per_block, ...
        //
        // 当前 cp.async 实验配置的 block 是 16x4，也就是 64 threads。因此每个线程
        // 对 A 做 256 / 64 = 4 个 float4 copy，对 B 也做 4 个 float4 copy。
        // 例如 tid=0 时：
        //   A vec_idx = 0, 64, 128, 192
        //     -> shared_a[0][0:4], shared_a[8][0:4],
        //        shared_a[16][0:4], shared_a[24][0:4]
        //     -> global A 对应 A[block_row + 0/8/16/24, k0 + 0 : k0 + 4)
        //   B vec_idx = 0, 64, 128, 192
        //     -> shared_b[0][0:4], shared_b[8][0:4],
        //        shared_b[16][0:4], shared_b[24][0:4]
        //     -> global B 对应 B[k0 + 0/8/16/24, block_col + 0 : block_col + 4)
        //
        // 再比如 tid=1 会搬同样几行上的下一组 4 个连续 float：
        //   A/B 的 local_k 或 local_col 从 0 变成 4，即 [4:8)。
        // 一个 cp.async copy 任务搬 4 个 float，也就是 16B。
        constexpr int kVecWidth = 4;

        // A tile 每一行有 kThreadTileK=32 个 float，所以每行有 32/4=8 个 vector copy 任务。
        constexpr int kAVectorsPerRow = kThreadTileK / kVecWidth;

        // 遍历当前线程负责的 A tile vector copy 任务。
        // vec_idx 是 A tile 内的 float4 编号，范围是 [0, 32*8)。
        for (int vec_idx = tid; vec_idx < kOutputBlockRows * kAVectorsPerRow; vec_idx += threads_per_block) {
            // vec_idx / 8 得到这个 float4 位于 A tile 的第几行。
            const int local_row = vec_idx / kAVectorsPerRow;

            // vec_idx % 8 得到这个 float4 是该行的第几个 vector；
            // 再乘 4 得到它在 shared_a 这一行里的起始 K 下标。
            const int local_k = (vec_idx % kAVectorsPerRow) * kVecWidth;

            // local_row 是 shared tile 内部行号，加上 block_row 得到 global A 的真实行号。
            const int global_row = block_row + local_row;

            // local_k 是当前 K tile 内部偏移，加上 k0 得到 global A 的真实 K 下标。
            const int global_k = k0 + local_k;

            // row-major A 的线性地址：A[global_row][global_k]。
            const int global_offset = global_row * problem.k + global_k;

            // 只有当 4 个 float 都在矩阵边界内，并且 global 地址 16B 对齐时，才使用 cp.async。
            if (global_row < problem.m && global_k + kVecWidth - 1 < problem.k && global_offset % kVecWidth == 0) {
                // 从 global A 连续搬 16B 到 shared_a[local_row][local_k : local_k+4)。
                cp_async_copy_16b(&shared_a[local_row][local_k], &a[global_offset]);
            } else {
                // 边界 tile 或非 16B 对齐地址走标量 fallback，保证 correctness。
                for (int lane = 0; lane < kVecWidth; ++lane) {
                    // lane 表示当前 float4 里的第几个 float。
                    const int global_k_lane = global_k + lane;

                    // 如果这个 scalar 仍然在 A 的合法范围内，就从 global A 读取。
                    if (global_row < problem.m && global_k_lane < problem.k) {
                        shared_a[local_row][local_k + lane] = a[global_row * problem.k + global_k_lane];
                    } else {
                        // 越界位置填 0，这样后续 compute 可以无条件读 shared memory。
                        shared_a[local_row][local_k + lane] = 0.0f;
                    }
                }
            }
        }

        // B tile 每一行有 kOutputBlockCols=32 个 float，所以每行也有 32/4=8 个 vector copy 任务。
        constexpr int kBVectorsPerRow = kOutputBlockCols / kVecWidth;

        // 遍历当前线程负责的 B tile vector copy 任务。
        // vec_idx 是 B tile 内的 float4 编号，范围是 [0, 32*8)。
        for (int vec_idx = tid; vec_idx < kThreadTileK * kBVectorsPerRow; vec_idx += threads_per_block) {
            // vec_idx / 8 得到这个 float4 位于 B tile 的第几行，也就是 local K 下标。
            const int local_k = vec_idx / kBVectorsPerRow;

            // vec_idx % 8 得到这个 float4 是该行的第几个 vector；
            // 再乘 4 得到它在 shared_b 这一行里的起始列下标。
            const int local_col = (vec_idx % kBVectorsPerRow) * kVecWidth;

            // local_k 是当前 K tile 内部偏移，加上 k0 得到 global B 的真实 K 行号。
            const int global_k = k0 + local_k;

            // local_col 是当前 C tile 内部列偏移，加上 block_col 得到 global B 的真实列号。
            const int global_col = block_col + local_col;

            // row-major B 的线性地址：B[global_k][global_col]。
            const int global_offset = global_k * problem.n + global_col;

            // 只有当 4 个 float 都在矩阵边界内，并且 global 地址 16B 对齐时，才使用 cp.async。
            if (global_k < problem.k && global_col + kVecWidth - 1 < problem.n && global_offset % kVecWidth == 0) {
                // 从 global B 连续搬 16B 到 shared_b[local_k][local_col : local_col+4)。
                cp_async_copy_16b(&shared_b[local_k][local_col], &b[global_offset]);
            } else {
                // 边界 tile 或非 16B 对齐地址走标量 fallback，保证 correctness。
                for (int lane = 0; lane < kVecWidth; ++lane) {
                    // lane 表示当前 float4 里的第几个 float。
                    const int global_col_lane = global_col + lane;

                    // 如果这个 scalar 仍然在 B 的合法范围内，就从 global B 读取。
                    if (global_k < problem.k && global_col_lane < problem.n) {
                        shared_b[local_k][local_col + lane] = b[global_k * problem.n + global_col_lane];
                    } else {
                        // 越界位置填 0，这样后续 compute 可以无条件读 shared memory。
                        shared_b[local_k][local_col + lane] = 0.0f;
                    }
                }
            }
        }

        // 当前线程把自己负责的所有 cp.async 都发出后，提交为一个 async copy group。
        // 后续调用方用 cp_async_wait_all() 等待这个 group 完成，再 __syncthreads() 让全 block 可见。
        cp_async_commit_group();
    }

    // 计算普通 shared_thread_tiled kernel 中“当前线程负责的 2x2 C 小块”的一段 K tile。
    // 注意：这个 helper 只给 shared_thread_tiled / shared_thread_tiled_double_buffer 使用。
    // 当前 cp.async 实验 kernel 使用独立的 thread tile 参数，它调用下面的
    // accumulate_cp_async_thread_tile。
    //
    // 输入 shared_a/shared_b 已经由整个 block 协作加载好，形状分别是：
    //   shared_a: 32 x 32，表示 A[block_row : block_row+32, k0 : k0+32)
    //   shared_b: 32 x 32，表示 B[k0 : k0+32, block_col : block_col+32)
    //
    // local_row0/local_col0 是当前线程负责的 2x2 C 小块在这个 32x32 output tile
    // 里的左上角坐标。函数会沿 kk=0..31 做 outer product，把结果累加进 acc。
    __device__ __forceinline__ void accumulate_thread_tile(
        const float shared_a[kOutputBlockRows][kThreadTileK],
        const float shared_b[kThreadTileK][kOutputBlockCols],
        int local_row0,
        int local_col0,
        float acc[kThreadTileM][kThreadTileN])
    {
        // 遍历当前 K tile 内的 32 个 K 位置。
        for (int kk = 0; kk < kThreadTileK; ++kk) {
            // a_frag 保存当前线程负责的 2 行 A 值：A[row0 + tm, kk]。
            float a_frag[kThreadTileM];

            // b_frag 保存当前线程负责的 2 列 B 值：B[kk, col0 + tn]。
            float b_frag[kThreadTileN];

            // 从 shared_a 取出当前 kk 对应的 2 个 A 元素，放到寄存器里复用。
            for (int tm = 0; tm < kThreadTileM; ++tm) {
                a_frag[tm] = shared_a[local_row0 + tm][kk];
            }

            // 从 shared_b 取出当前 kk 对应的 2 个 B 元素，放到寄存器里复用。
            for (int tn = 0; tn < kThreadTileN; ++tn) {
                b_frag[tn] = shared_b[kk][local_col0 + tn];
            }

            // 做一个 2x2 outer product：
            //   acc[tm][tn] += A[row0+tm, kk] * B[kk, col0+tn]
            for (int tm = 0; tm < kThreadTileM; ++tm) {
                for (int tn = 0; tn < kThreadTileN; ++tn) {
                    acc[tm][tn] += a_frag[tm] * b_frag[tn];
                }
            }
        }
    }

    // 把普通 shared_thread_tiled kernel 中当前线程的 2x2 accumulator 写回 global C。
    //
    // row0/col0 是当前线程负责的 2x2 C 小块在 global C 里的左上角。
    // 边界 block 可能越过 M/N，所以写回时逐元素检查 row/col 是否合法。
    __device__ __forceinline__ void store_thread_tile(GemmProblem problem,
        float* __restrict__ c,
        int row0,
        int col0,
        const float acc[kThreadTileM][kThreadTileN])
    {
        // 遍历当前线程负责的 2 行。
        for (int tm = 0; tm < kThreadTileM; ++tm) {
            const int row = row0 + tm;

            // 如果这一行已经超出 C 的 M 维度，跳过整行。
            if (row >= problem.m) {
                continue;
            }

            // 遍历当前线程负责的 2 列。
            for (int tn = 0; tn < kThreadTileN; ++tn) {
                const int col = col0 + tn;

                // 只有列号合法时才写回，避免边界 tile 越界。
                if (col < problem.n) {
                    // row-major C 的线性地址：C[row][col]。
                    const int offset = row * problem.n + col;

                    // GEMM epilogue: C = alpha * accum + beta * C。
                    c[offset] = problem.alpha * acc[tm][tn] + problem.beta * c[offset];
                }
            }
        }
    }

    // 计算 cp.async kernel 中“当前线程负责的小 C tile”的一段 K tile。
    //
    // 和 accumulate_thread_tile 的逻辑相同，只是当前 cp.async 实验版使用
    // kCpAsyncThreadTileM x kCpAsyncThreadTileN 的独立配置。
    __device__ __forceinline__ void accumulate_cp_async_thread_tile(
        const float shared_a[kOutputBlockRows][kThreadTileK],
        const float shared_b[kThreadTileK][kOutputBlockCols],
        int local_row0,
        int local_col0,
        float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN])
    {
        // 遍历当前 K tile 内的 32 个 K 位置。
        for (int kk = 0; kk < kThreadTileK; ++kk) {
            // 当前线程负责 kCpAsyncThreadTileM 行 C，所以每个 kk 需要这些 A 元素。
            float a_frag[kCpAsyncThreadTileM];

            // 当前线程负责 kCpAsyncThreadTileN 列 C，所以每个 kk 需要这些 B 元素。
            float b_frag[kCpAsyncThreadTileN];

            // 从 shared_a 取出 A[row0 : row0+kCpAsyncThreadTileM, kk]。
            for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
                a_frag[tm] = shared_a[local_row0 + tm][kk];
            }

            // 从 shared_b 取出 B[kk, col0 : col0+kCpAsyncThreadTileN]。
            for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                b_frag[tn] = shared_b[kk][local_col0 + tn];
            }

            // 做一个 kCpAsyncThreadTileM x kCpAsyncThreadTileN outer product。
            for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
                for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                    acc[tm][tn] += a_frag[tm] * b_frag[tn];
                }
            }
        }
    }

    // 把 cp.async kernel 中当前线程的小 C tile accumulator 写回 global C。
    //
    // 逻辑和 store_thread_tile 一样，只是写回元素数量由 cp.async 专用 tile 参数决定。
    __device__ __forceinline__ void store_cp_async_thread_tile(GemmProblem problem,
        float* __restrict__ c,
        int row0,
        int col0,
        const float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN])
    {
        // 遍历当前线程负责的 kCpAsyncThreadTileM 行。
        for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
            const int row = row0 + tm;

            // 边界 block 上，超出 M 的行不写。
            if (row >= problem.m) {
                continue;
            }

            // 遍历当前线程负责的 kCpAsyncThreadTileN 列。
            for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                const int col = col0 + tn;

                // 边界 block 上，超出 N 的列不写。
                if (col < problem.n) {
                    // row-major C 的线性地址：C[row][col]。
                    const int offset = row * problem.n + col;

                    // GEMM epilogue: C = alpha * accum + beta * C。
                    c[offset] = problem.alpha * acc[tm][tn] + problem.beta * c[offset];
                }
            }
        }
    }

    // 基础 thread/register tiled GEMM。
    //
    // 这个 kernel 站在 shared_k_tiled 的基础上继续优化：
    //   C output block: 32 x 32
    //   K tile:       32
    //   thread block: 16 x 16
    //   每个 thread:  2 x 2 个 C 元素
    //
    // shared_k_tiled 是每个线程只算一个 C 元素，这里每个线程维护 4 个
    // accumulator，让从 shared memory 读出来的 A/B 数据在寄存器里复用。
    __global__ void shared_thread_tiled_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        // 共享内存里存放 A 的 32 rows x 32 K 切片，以及 B 的 32 K x 32 cols 切片。
        // ktile是32，blk是16x16，所以每个线程负责2x2个C元素，blk覆盖的C输出块是32x32。
        __shared__ float shared_a[kOutputBlockRows][kThreadTileK];
        __shared__ float shared_b[kThreadTileK][kOutputBlockCols];

        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int threads_per_block = blockDim.x * blockDim.y;

        // 当前blk负责的C输出的起始行/列（全局）
        const int block_row = blockIdx.y * kOutputBlockRows;
        const int block_col = blockIdx.x * kOutputBlockCols;

        // 当前线程负责的C输出的起始行/列（全局，2*2的左上角位置）
        const int row0 = block_row + threadIdx.y * kThreadTileM;
        const int col0 = block_col + threadIdx.x * kThreadTileN;

        float acc[kThreadTileM][kThreadTileN] = { };

        for (int k0 = 0; k0 < problem.k; k0 += kThreadTileK) {
            // 256 个线程协作加载 A/B 的 32x32 K tile 到 shared memory。
            load_thread_tile_to_shared(problem, a, b, shared_a, shared_b, k0,
                block_row, block_col, tid, threads_per_block);

            __syncthreads();

            // 当前线程负责的 2x2 个 C 元素在 shared memory 中的局部行/列号（左上角）
            const int local_row0 = threadIdx.y * kThreadTileM;
            const int local_col0 = threadIdx.x * kThreadTileN;

            accumulate_thread_tile(shared_a, shared_b, local_row0, local_col0, acc);

            __syncthreads();
        }

        store_thread_tile(problem, c, row0, col0, acc);
    }

    // 同步 double-buffer 学习版。
    //
    // 这个版本使用两份 shared memory：
    //   shared_a[0/1], shared_b[0/1]
    //
    // 当前还没有使用 cp.async，所以 global->shared 的加载仍然是同步普通 load。
    // 因此它主要用于理解 ping-pong buffer 结构，不一定比 shared_thread_tiled 更快。
    // 下一步把“加载 next tile”替换成 cp.async 后，才有机会把加载和计算重叠起来。
    __global__ void shared_thread_tiled_double_buffer_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        __shared__ float shared_a[2][kOutputBlockRows][kThreadTileK];
        __shared__ float shared_b[2][kThreadTileK][kOutputBlockCols];

        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int threads_per_block = blockDim.x * blockDim.y;

        const int block_row = blockIdx.y * kOutputBlockRows;
        const int block_col = blockIdx.x * kOutputBlockCols;

        const int row0 = block_row + threadIdx.y * kThreadTileM;
        const int col0 = block_col + threadIdx.x * kThreadTileN;
        const int local_row0 = threadIdx.y * kThreadTileM;
        const int local_col0 = threadIdx.x * kThreadTileN;

        float acc[kThreadTileM][kThreadTileN] = { };

        int current_buffer = 0;
        load_thread_tile_to_shared(problem, a, b, shared_a[current_buffer],
            shared_b[current_buffer], 0, block_row, block_col, tid,
            threads_per_block);
        __syncthreads();

        for (int k0 = 0; k0 < problem.k; k0 += kThreadTileK) {
            const int next_k0 = k0 + kThreadTileK;
            const int next_buffer = current_buffer ^ 1;

            // 同步版 double buffer：先把下一轮 K tile 放进另一份 shared buffer。
            // 这里还不能隐藏加载延迟；真正 overlap 要等 cp.async 版本。
            if (next_k0 < problem.k) {
                load_thread_tile_to_shared(problem, a, b, shared_a[next_buffer],
                    shared_b[next_buffer], next_k0, block_row, block_col, tid,
                    threads_per_block);
            }

            __syncthreads();

            accumulate_thread_tile(shared_a[current_buffer],
                shared_b[current_buffer], local_row0, local_col0, acc);

            // 确保所有线程都读完 current_buffer，再让下一轮复用它。
            __syncthreads();
            current_buffer = next_buffer;
        }

        store_thread_tile(problem, c, row0, col0, acc);
    }

    // cp.async double-buffer 版本。
    //
    // 和同步 double-buffer 的结构相同，都是两份 shared memory 做 ping-pong。
    // 区别是 next tile 的 global->shared 搬运使用 cp.async 发起，然后当前线程
    // 继续计算 current tile，最后 wait/sync 确保 next tile 可用。
    __global__ void shared_thread_tiled_cp_async_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        // double buffer 需要两份 shared memory，分别存放 A/B 的 32x32 K tile。
        __shared__ __align__(16) float shared_a[2][kOutputBlockRows][kThreadTileK];
        __shared__ __align__(16) float shared_b[2][kThreadTileK][kOutputBlockCols];

        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int threads_per_block = blockDim.x * blockDim.y;

        // blk的左上角（全局）
        const int block_row = blockIdx.y * kOutputBlockRows;
        const int block_col = blockIdx.x * kOutputBlockCols;

        // 当前thread的左上角（全局）
        const int row0 = block_row + threadIdx.y * kCpAsyncThreadTileM;
        const int col0 = block_col + threadIdx.x * kCpAsyncThreadTileN;
        const int local_row0 = threadIdx.y * kCpAsyncThreadTileM;
        const int local_col0 = threadIdx.x * kCpAsyncThreadTileN;

        float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN] = { };

        int current_buffer = 0;
        load_thread_tile_to_shared_cp_async(problem, a, b, shared_a[current_buffer],
            shared_b[current_buffer], 0, block_row, block_col, tid,
            threads_per_block);
        cp_async_wait_all();
        __syncthreads();

        // ktile 循环
        for (int k0 = 0; k0 < problem.k; k0 += kThreadTileK) {
            const int next_k0 = k0 + kThreadTileK;
            const int next_buffer = current_buffer ^ 1;
            const bool has_next_tile = next_k0 < problem.k;

            // 先加载下一轮会用的ktile的 A/B 到另一份 shared buffer，使用 cp.async 发起。
            if (has_next_tile) {
                load_thread_tile_to_shared_cp_async(problem, a, b,
                    shared_a[next_buffer], shared_b[next_buffer], next_k0,
                    block_row, block_col, tid, threads_per_block);
            }

            // 计算这一轮 ktile，把当前线程的小 C tile 累加到 acc。
            accumulate_cp_async_thread_tile(shared_a[current_buffer],
                shared_b[current_buffer], local_row0, local_col0, acc);

            if (has_next_tile) {
                cp_async_wait_all();
                __syncthreads();
            }

            current_buffer = next_buffer;
        }

        // 这里才把acc的结果store
        store_cp_async_thread_tile(problem, c, row0, col0, acc);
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

    const dim3 block(kSharedKBlockCols, kSharedKBlockRows);
    if (block.x != kSharedKTileK || block.y != kSharedKTileK) {
        throw std::invalid_argument(
            "shared_k_tiled assumes blockDim.x == blockDim.y == kSharedKTileK. "
            "Update the cooperative loading code before changing block size or kSharedKTileK.");
    }

    const dim3 grid((problem.n + block.x - 1) / block.x,
        (problem.m + block.y - 1) / block.y);

    const std::size_t shared_bytes = (static_cast<std::size_t>(block.y) * kSharedKTileK + static_cast<std::size_t>(kSharedKTileK) * block.x) * sizeof(float);

    shared_k_tiled_kernel<<<grid, block, shared_bytes, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shared_thread_tiled(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    const dim3 block(kThreadBlockCols, kThreadBlockRows);
    const dim3 grid((problem.n + kOutputBlockCols - 1) / kOutputBlockCols,
        (problem.m + kOutputBlockRows - 1) / kOutputBlockRows);
    shared_thread_tiled_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shared_thread_tiled_double_buffer(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    const dim3 block(kThreadBlockCols, kThreadBlockRows);
    const dim3 grid((problem.n + kOutputBlockCols - 1) / kOutputBlockCols,
        (problem.m + kOutputBlockRows - 1) / kOutputBlockRows);
    shared_thread_tiled_double_buffer_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shared_thread_tiled_cp_async(const GemmProblem& problem,
    const float* a,
    const float* b,
    float* c,
    cudaStream_t stream)
{
    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        throw std::invalid_argument("GEMM dimensions must be positive");
    }

    const dim3 block(kCpAsyncBlockCols, kCpAsyncBlockRows);
    const dim3 grid((problem.n + kOutputBlockCols - 1) / kOutputBlockCols,
        (problem.m + kOutputBlockRows - 1) / kOutputBlockRows);
    shared_thread_tiled_cp_async_kernel<<<grid, block, 0, stream>>>(problem, a, b, c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gemm
