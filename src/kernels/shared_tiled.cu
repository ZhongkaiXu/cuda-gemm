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
    // 保持 block 覆盖 32x32 输出不变，但每个线程从 2x2 改成 4x4，
    // 这样 block 从 16x16 threads 变成 8x8 threads，每个线程计算量更大。
    constexpr int kCpAsyncThreadTileM = 4;
    constexpr int kCpAsyncThreadTileN = 4;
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
        constexpr int kVecWidth = 4;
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

    __device__ __forceinline__ void cp_async_copy_16b(void* shared_dst,
        const void* global_src)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned shared_addr = shared_ptr_to_uint(shared_dst);
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(shared_addr), "l"(global_src));
#else
        const float4 value = *reinterpret_cast<const float4*>(global_src);
        *reinterpret_cast<float4*>(shared_dst) = value;
#endif
    }

    __device__ __forceinline__ void cp_async_commit_group()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    }

    __device__ __forceinline__ void cp_async_wait_all()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
    }

    __device__ __forceinline__ void cp_async_wait_keep_one_group()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 1;\n" ::);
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
        constexpr int kVecWidth = 4;
        constexpr int kAVectorsPerRow = kThreadTileK / kVecWidth;
        for (int vec_idx = tid; vec_idx < kOutputBlockRows * kAVectorsPerRow; vec_idx += threads_per_block) {
            const int local_row = vec_idx / kAVectorsPerRow;
            const int local_k = (vec_idx % kAVectorsPerRow) * kVecWidth;
            const int global_row = block_row + local_row;
            const int global_k = k0 + local_k;
            const int global_offset = global_row * problem.k + global_k;

            if (global_row < problem.m && global_k + kVecWidth - 1 < problem.k && global_offset % kVecWidth == 0) {
                cp_async_copy_16b(&shared_a[local_row][local_k], &a[global_offset]);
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

        constexpr int kBVectorsPerRow = kOutputBlockCols / kVecWidth;
        for (int vec_idx = tid; vec_idx < kThreadTileK * kBVectorsPerRow; vec_idx += threads_per_block) {
            const int local_k = vec_idx / kBVectorsPerRow;
            const int local_col = (vec_idx % kBVectorsPerRow) * kVecWidth;
            const int global_k = k0 + local_k;
            const int global_col = block_col + local_col;
            const int global_offset = global_k * problem.n + global_col;

            if (global_k < problem.k && global_col + kVecWidth - 1 < problem.n && global_offset % kVecWidth == 0) {
                cp_async_copy_16b(&shared_b[local_k][local_col], &b[global_offset]);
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

        cp_async_commit_group();
    }

    __device__ __forceinline__ void accumulate_thread_tile(
        const float shared_a[kOutputBlockRows][kThreadTileK],
        const float shared_b[kThreadTileK][kOutputBlockCols],
        int local_row0,
        int local_col0,
        float acc[kThreadTileM][kThreadTileN])
    {
        for (int kk = 0; kk < kThreadTileK; ++kk) {
            float a_frag[kThreadTileM];
            float b_frag[kThreadTileN];

            for (int tm = 0; tm < kThreadTileM; ++tm) {
                a_frag[tm] = shared_a[local_row0 + tm][kk];
            }
            for (int tn = 0; tn < kThreadTileN; ++tn) {
                b_frag[tn] = shared_b[kk][local_col0 + tn];
            }

            for (int tm = 0; tm < kThreadTileM; ++tm) {
                for (int tn = 0; tn < kThreadTileN; ++tn) {
                    acc[tm][tn] += a_frag[tm] * b_frag[tn];
                }
            }
        }
    }

    __device__ __forceinline__ void store_thread_tile(GemmProblem problem,
        float* __restrict__ c,
        int row0,
        int col0,
        const float acc[kThreadTileM][kThreadTileN])
    {
        for (int tm = 0; tm < kThreadTileM; ++tm) {
            const int row = row0 + tm;
            if (row >= problem.m) {
                continue;
            }
            for (int tn = 0; tn < kThreadTileN; ++tn) {
                const int col = col0 + tn;
                if (col < problem.n) {
                    const int offset = row * problem.n + col;
                    c[offset] = problem.alpha * acc[tm][tn] + problem.beta * c[offset];
                }
            }
        }
    }

    __device__ __forceinline__ void accumulate_cp_async_thread_tile(
        const float shared_a[kOutputBlockRows][kThreadTileK],
        const float shared_b[kThreadTileK][kOutputBlockCols],
        int local_row0,
        int local_col0,
        float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN])
    {
        for (int kk = 0; kk < kThreadTileK; ++kk) {
            float a_frag[kCpAsyncThreadTileM];
            float b_frag[kCpAsyncThreadTileN];

            for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
                a_frag[tm] = shared_a[local_row0 + tm][kk];
            }
            for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                b_frag[tn] = shared_b[kk][local_col0 + tn];
            }

            for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
                for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                    acc[tm][tn] += a_frag[tm] * b_frag[tn];
                }
            }
        }
    }

    __device__ __forceinline__ void store_cp_async_thread_tile(GemmProblem problem,
        float* __restrict__ c,
        int row0,
        int col0,
        const float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN])
    {
        for (int tm = 0; tm < kCpAsyncThreadTileM; ++tm) {
            const int row = row0 + tm;
            if (row >= problem.m) {
                continue;
            }
            for (int tn = 0; tn < kCpAsyncThreadTileN; ++tn) {
                const int col = col0 + tn;
                if (col < problem.n) {
                    const int offset = row * problem.n + col;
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

        float acc[kThreadTileM][kThreadTileN] = {};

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

        float acc[kThreadTileM][kThreadTileN] = {};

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

    // cp.async 3-stage pipeline 版本。
    //
    // 先预取 tile0/tile1，然后每轮在计算 tile i 时发起 tile i+2 的
    // global->shared 搬运。这样 shared memory 中最多有 3 个 stage：
    //   - 当前正在计算的 tile
    //   - 下一轮马上要计算的 tile
    //   - 正在异步搬运的 future tile
    __global__ void shared_thread_tiled_cp_async_kernel(GemmProblem problem,
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c)
    {
        constexpr int kPipelineStages = 3;
        __shared__ __align__(16) float shared_a[kPipelineStages][kOutputBlockRows][kThreadTileK];
        __shared__ __align__(16) float shared_b[kPipelineStages][kThreadTileK][kOutputBlockCols];

        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int threads_per_block = blockDim.x * blockDim.y;

        const int block_row = blockIdx.y * kOutputBlockRows;
        const int block_col = blockIdx.x * kOutputBlockCols;

        const int row0 = block_row + threadIdx.y * kCpAsyncThreadTileM;
        const int col0 = block_col + threadIdx.x * kCpAsyncThreadTileN;
        const int local_row0 = threadIdx.y * kCpAsyncThreadTileM;
        const int local_col0 = threadIdx.x * kCpAsyncThreadTileN;

        float acc[kCpAsyncThreadTileM][kCpAsyncThreadTileN] = {};

        const int tile_count = (problem.k + kThreadTileK - 1) / kThreadTileK;
        const int prologue_tiles = tile_count < 2 ? tile_count : 2;

        for (int tile = 0; tile < prologue_tiles; ++tile) {
            const int stage = tile % kPipelineStages;
            load_thread_tile_to_shared_cp_async(problem, a, b, shared_a[stage],
                shared_b[stage], tile * kThreadTileK, block_row, block_col, tid,
                threads_per_block);
        }

        if (prologue_tiles > 1) {
            cp_async_wait_keep_one_group();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        for (int tile = 0; tile < tile_count; ++tile) {
            const int current_stage = tile % kPipelineStages;
            const int future_tile = tile + 2;
            const bool has_future_tile = future_tile < tile_count;

            if (has_future_tile) {
                const int future_stage = future_tile % kPipelineStages;
                load_thread_tile_to_shared_cp_async(problem, a, b,
                    shared_a[future_stage], shared_b[future_stage],
                    future_tile * kThreadTileK,
                    block_row, block_col, tid, threads_per_block);
            }

            accumulate_cp_async_thread_tile(shared_a[current_stage],
                shared_b[current_stage], local_row0, local_col0, acc);

            if (tile + 1 < tile_count) {
                if (has_future_tile) {
                    cp_async_wait_keep_one_group();
                } else {
                    cp_async_wait_all();
                }
                __syncthreads();
            }
        }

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
