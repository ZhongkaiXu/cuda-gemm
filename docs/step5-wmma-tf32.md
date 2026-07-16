# Step 5: WMMA TF32 Tensor Core

这一阶段开始单独进入 Tensor Core 路线。目标不是覆盖前面的 FP32 CUDA core kernel，而是新增一条独立的 `wmma_tf32` 学习线。

## 对齐 cuBLAS baseline

在进入 Tensor Core 前，先把 benchmark 里的 cuBLAS math mode 显式设置为 TF32：

```cpp
cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)
```

这样 cuBLAS baseline 和后续自定义 Tensor Core kernel 都使用 TF32 Tensor Core 路径，比较口径更清楚。

显式设置后，cuBLAS 性能明显提高：

```text
cublas,cublasSgemm,1024,1024,1024,0.0843264,25466.3,0,0
```

这说明之前 `cublasSgemm` 虽然是 FP32 API，但并没有明确固定到当前这个 TF32 Tensor Core math mode。现在 cuBLAS baseline 更新到约 `25.5 TFLOPS`。

## 初版 wmma_tf32

第一版 `wmma_tf32` 是最小学习版：

```text
一个 CUDA block = 一个 warp = 32 threads
一个 warp 计算一个 16x16 C tile
K 方向每次使用一个 m16n16k8 TF32 WMMA tile
```

核心计算流程：

```text
for k0 in 0..K step 8:
    load A[16x8] fragment
    load B[8x16] fragment
    acc[16x16] += A[16x8] * B[8x16]
store acc[16x16]
```

对应 WMMA API：

```text
fragment
load_matrix_sync
mma_sync
store_matrix_sync
```

初版 benchmark：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.0843264,25466.3,0,0
custom,naive,1024,1024,1024,0.975718,2200.93,0.013283,0.0129523
custom,thread_tiled_skeleton,1024,1024,1024,0.97577,2200.81,0.013283,0.0129523
custom,shared_tiled_skeleton,1024,1024,1024,5.27524,407.087,0.013283,0.0129523
custom,shared_k_tiled,1024,1024,1024,0.633702,3388.79,0.013283,0.0129523
custom,shared_thread_tiled,1024,1024,1024,0.222771,9639.86,0.013283,0.0129523
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.22441,9569.48,0.013283,0.0129523
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.177509,12097.9,0.013283,0.0129523
custom,wmma_tf32,1024,1024,1024,0.229018,9376.94,0,0
```

## 观察

初版 `wmma_tf32` 的 correctness 已经和 cuBLAS TF32 reference 对齐，误差为 `0`。这说明基本 WMMA/TF32 数据路径是正确的。

性能只有约 `9.38 TFLOPS`，低于当前最好的 FP32 CUDA core kernel。这是预期内的，因为第一版结构非常薄：

- 一个 block 只有一个 warp，block 数很多，调度粒度太小。
- 每个 block 只计算一个 `16x16` C tile。
- 没有 shared memory staging。
- 没有 cp.async。
- 没有多 warp/block 的 CTA tile 复用。

因此下一步先做最直接的结构升级：让一个 block 放多个 warp，每个 warp 计算一个 `16x16` WMMA tile。

## 下一步方向

先从：

```text
1 block = 1 warp
1 block computes 16x16 C
```

升级为：

```text
1 block = 8 warps = 256 threads
1 block computes 64x32 C
每个 warp computes one 16x16 C tile
```

这一步仍然不引入 shared memory staging，目的是先减少 block 调度开销，并建立多 warp/block 的 Tensor Core kernel 结构。

## 多 warp/block 版本

上一版先把 `wmma_tf32` 从单 warp/block 升级为：

```text
1 block = 8 warps = 256 threads
1 warp computes one 16x16 C tile
1 block computes 4x2 WMMA tiles = 64x32 C output block
```

block 内 warp 的布局：

```text
warp_id 0 -> block tile 内第 0 行、第 0 列的 16x16 tile
warp_id 1 -> block tile 内第 0 行、第 1 列的 16x16 tile
warp_id 2 -> block tile 内第 1 行、第 0 列的 16x16 tile
...
warp_id 7 -> block tile 内第 3 行、第 1 列的 16x16 tile
```

这个多 warp/block 版本仍然是学习版：

- 每个 warp 仍然直接从 global memory 用 `load_matrix_sync` 加载 A/B fragment。
- 暂时没有把 A/B tile 先搬到 shared memory。
- 暂时没有 cp.async pipeline。
- 每个 warp 独立计算自己的 `16x16` C tile，warp 之间还没有共享 A/B 数据。

预期上，这个版本应该比单 warp/block 减少一些 block 调度开销，但距离高性能 Tensor Core GEMM 仍有较大空间。下一步重点就是 shared memory staging，让多个 warp 复用同一个 block 内的 A/B tile。

## Shared memory staging 版本

当前代码继续把 `wmma_tf32` 的数据路径改成：

```text
global memory
    -> block cooperative load
shared_a[64][8], shared_b[8][32]
    -> each warp load_matrix_sync
WMMA fragment
    -> mma_sync
accumulator
```

每轮 `k0`，整个 block 协作加载：

```text
A tile: A[block_row0 : block_row0 + 64, k0 : k0 + 8]
B tile: B[k0 : k0 + 8, block_col0 : block_col0 + 32]
```

然后 8 个 warp 从 shared memory 中读取自己的子 tile：

```text
warp A fragment: 16 x 8
warp B fragment: 8 x 16
warp C tile:     16 x 16
```

这一步开始产生 block 内数据复用：

- 同一行的两个 warp 负责不同 N tile，但复用同一段 A tile。
- 同一列的四个 warp 负责不同 M tile，但复用同一段 B tile。

同步结构：

```text
load A/B from global to shared
__syncthreads()
load_matrix_sync from shared
mma_sync
__syncthreads()
```

第二个 `__syncthreads()` 是为了防止某些 warp 提前进入下一轮 `k0`，覆盖 shared memory，而其他 warp 还在使用当前 shared tile。

注意：因为 shared-memory WMMA 路径里有 block-level synchronization，所以当前实现只有整个 `64x32` block tile 完整、且 `K` 是 `8` 的倍数时才走 WMMA shared path。边界 block 和 K tail 暂时让整个 block 走 FP32 fallback，避免部分 warp 进入 `__syncthreads()`、部分 warp 提前返回导致死锁。

这一步仍然没有使用 `cp.async`，global -> shared 是普通同步 load。后续可以继续把这段 cooperative load 替换成 `cp.async`，再做 double buffer / pipeline。

## 实测结果：普通 shared staging 退步

shared staging 版本 benchmark：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.08448,25420,0,0
custom,naive,1024,1024,1024,0.97623,2199.77,0.013283,0.0129523
custom,thread_tiled_skeleton,1024,1024,1024,0.976128,2200,0.013283,0.0129523
custom,shared_tiled_skeleton,1024,1024,1024,5.34671,401.646,0.013283,0.0129523
custom,shared_k_tiled,1024,1024,1024,0.748237,2870.06,0.013283,0.0129523
custom,shared_thread_tiled,1024,1024,1024,0.222822,9637.65,0.013283,0.0129523
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.223539,9606.74,0.013283,0.0129523
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.176128,12192.7,0.013283,0.0129523
custom,wmma_tf32,1024,1024,1024,0.306944,6996.34,0,0
```

对比上一版 multi-warp direct global-load WMMA：

```text
direct global-load WMMA: 0.212326 ms, 10114.1 GFLOPS
ordinary shared staging: 0.306944 ms,  6996.34 GFLOPS
```

普通同步 shared staging 退步约 `30.8%`。

这个实验说明，当前朴素 shared staging 没有带来收益：

- `Ktile=8` 太薄，每轮都要付出 `__syncthreads()` 开销。
- `K=1024` 时有 `128` 轮 K tile，同步开销被放大。
- global direct load 的重复访问可能已经被 L1/L2 cache 缓解。
- shared staging 多了 global->shared load/store、shared->fragment load，以及两次 block-level sync。
- 当前 shared layout 也不是 Tensor Core 高性能常用 layout，可能没有匹配 WMMA shared load 的最佳访问模式。

因此暂时回退到 multi-warp direct global-load WMMA 版本。后续如果继续做 shared memory，应该直接结合更合理的 K stage、double buffering、`cp.async` 或 warp-level 多 tile 复用，而不是继续沿这个普通同步 shared staging 版本推进。

## Warp 内双 tile 复用实验

在回退到 direct global-load WMMA 后，继续尝试让一个 warp 计算两个 `16x16`
WMMA tile，用 fragment 级别的数据复用替代普通 shared staging。

### 横向两个 tile：复用 A fragment

第一版让一个 warp 计算横向相邻的两个 C tile：

```text
warp output: 16x32
block output: 64x64

for k0 in 0..K step 8:
    load A[16x8] once
    load B0[8x16]
    load B1[8x16]
    acc0 += A * B0
    acc1 += A * B1
```

这版相当于复用同一个 A fragment，分别更新左右两个 `16x16` accumulator。

benchmark：

```text
custom,wmma_tf32,1024,1024,1024,0.165734,12957.4,0,0
```

对比之前 multi-warp direct global-load 版本：

```text
one tile per warp: 0.212326 ms, 10114.1 GFLOPS
two cols per warp: 0.165734 ms, 12957.4 GFLOPS
```

性能提升约 `28.1%`。这说明在当前 direct global-load WMMA 路径下，
warp 内横向扩展、复用 A fragment 是有效的。

### 纵向两个 tile：复用 B fragment

随后做对照实验：让一个 warp 计算纵向相邻的两个 C tile：

```text
warp output: 32x16
block output: 128x32

for k0 in 0..K step 8:
    load A0[16x8]
    load A1[16x8]
    load B[8x16] once
    acc0 += A0 * B
    acc1 += A1 * B
```

这个版本复用同一个 B fragment。直觉上 B 在 row-major 矩阵中跨 K 行访问，
复用 B 可能更有价值；但实测明显退步：

```text
custom,wmma_tf32,1024,1024,1024,0.276838,7757.17,0,0
```

对比：

```text
reuse A / 16x32 warp tile: 0.165734 ms, 12957.4 GFLOPS
reuse B / 32x16 warp tile: 0.276838 ms,  7757.17 GFLOPS
```

这个结果说明当前实现不适合沿 M 方向扩展 warp tile。可能原因包括：

- A fragment 变成两次 load，抵消了 B fragment 复用收益。
- `128x32` block 形状改变了 CTA 在 M/N 方向的调度和 cache 行为。
- `load_matrix_sync` 对 row-major A/B fragment 的实际访存形态，不一定符合“B 跨行所以更贵”的直觉判断。
- 两个 A fragment 加两个 accumulator 的寄存器压力和指令调度，可能比横向复用 A 更差。

因此当前应保留 `16x32` / 复用 A fragment 作为下一步优化基线，
暂时不要沿 `32x16` / 复用 B fragment 方向继续推进。

## K 方向 unroll 与 epilogue fast path

在确认 `16x32` / 复用 A fragment 是当前最好 warp tile 方向后，继续沿两个小步实验推进：

1. K 方向循环展开。
2. `alpha=1, beta=0` benchmark 场景下的 direct global store epilogue。

### K loop unroll

WMMA TF32 的指令 tile 是 `m16n16k8`，所以 `K=1024` 时原始循环需要跑 `128`
轮。每一轮都做：

```text
load A[16x8]
load B0[8x16]
load B1[8x16]
convert to TF32
acc0 += A * B0
acc1 += A * B1
```

K 方向 unroll 不改变数学计算，也不改变 warp/block tile 形状，只是把多个连续
`k0` tile 放进同一层循环里，减少短循环开销，并给编译器更多指令调度空间。

先试 `kKUnroll=2`，性能有小幅提升：

```text
16x32 baseline: 0.165734 ms, 12957.4 GFLOPS
K unroll = 2:   0.163686 ms, 13119.5 GFLOPS
```

继续试 `kKUnroll=4`，仍然提升：

```text
K unroll = 4:   0.159693 ms, 13447.6 GFLOPS
```

随后尝试 `kKUnroll=8`，实测不如 `4`。这说明当前 kernel 的 K-loop 展开有收益，
但继续扩大 unroll 会遇到边际收益下降，可能来自代码体积、寄存器分配、指令调度或
occupancy 的综合影响。因此当前保留 `kKUnroll=4` 作为默认配置。

### Direct global store epilogue

当前 benchmark 使用：

```text
alpha = 1.0
beta  = 0.0
```

在这个特定场景下，WMMA accumulator 不需要先落到 shared memory 再做逐元素
`alpha * acc + beta * C`。可以直接：

```text
store acc0 -> global C left  16x16 tile
store acc1 -> global C right 16x16 tile
```

非默认 `alpha/beta` 仍然保留 shared memory epilogue，保证通用路径不变。

direct store epilogue 后，最新 benchmark 结果为：

```text
K unroll = 4 + direct store epilogue: 0.144128 ms, 14899.8 GFLOPS
```

这已经接近 `15 TFLOPS`，说明 epilogue fast path 对当前 benchmark 仍有明确收益。
这个优化是特定于 `alpha=1, beta=0` 的 fast path，不代表完整 GEMM epilogue
已经优化完成，但可以作为当前 Tensor Core 学习线的性能上限探针。

## 当前阶段小结

截至今天，`wmma_tf32` 主线从最初的 direct global-load multi-warp 版本：

```text
one 16x16 tile per warp: 10114.1 GFLOPS
```

推进到：

```text
16x32 warp tile
reuse A fragment
K unroll = 4
direct global store epilogue for alpha=1,beta=0
```

当前最新记录结果为 `14899.8 GFLOPS`，已经接近 `15 TFLOPS`。

有效的方向：

- 一个 warp 计算横向两个 `16x16` tile，复用 A fragment。
- K loop 展开到 `4`。
- benchmark fast path 下直接把 accumulator store 到 global C。

暂时失败或不继续推进的方向：

- 普通 `Ktile=8` shared staging。
- 一个 warp 纵向两个 tile，复用 B fragment。
- K loop unroll 到 `8`。

### Shared K-stage=32 再实验

在 direct global-load 版本达到 `14899.8 GFLOPS` 后，又尝试了一版更厚的
shared staging：

```text
block output: 64x64
warp output: 16x32
K stage: 32

每个 K stage:
    block 协作加载 A[64x32] 到 shared
    block 协作加载 B[32x64] 到 shared
    global -> shared 使用 float4 vectorized load
    __syncthreads()

    stage 内执行 4 个 m16n16k8 WMMA tile
    __syncthreads()
```

这个实验的目的，是验证之前 shared staging 失败是否只是因为 `Ktile=8` 太薄。
但实测结果仍然明显退步：

```text
direct global-load baseline:    0.144128 ms, 14899.8 GFLOPS
shared K-stage=32 + float4:     0.190003 ms, 11302.4 GFLOPS
```

这说明在当前 WMMA API 学习版里，显式 shared staging 仍然没有赢过 direct
global load + cache。可能原因包括：

- 每个 `K stage=32` 仍然需要两次 block-level synchronization，`K=1024` 时一共 `32` 个 stage。
- 数据路径多了 global -> shared 写入和 shared -> WMMA fragment 读取。
- direct global-load 版本里的重复 A/B fragment 访问，可能已经被 L1/L2 cache 缓解。
- 当前 shared layout 是普通 row-major，不一定适合 Tensor Core shared-memory feed。
- 如果不进入更底层的 `mma.sync`、shared swizzle 和异步流水线，
  WMMA shared load 的收益空间有限。

因此这版 shared K-stage=32 也回退。下一阶段不再继续堆同步 shared staging；
如果继续围绕 shared memory 优化，应直接进入更底层的 `mma.sync`、
shared layout swizzle 和 `cp.async` pipeline。TF32 operand 是 32-bit register
fragment，不直接照搬 FP16/BF16 的 `ldmatrix.b16` 路线。否则，短期内应回到
direct global-load 主线，尝试更大的 CTA/warp tile 形状。
