# Step 6: Inline PTX MMA TF32

这一阶段新增一条独立的底层 Tensor Core 路线：`mma_sync_tf32`。它不替换
`wmma_tf32`，而是作为后续 `mma.sync / shared swizzle / cp.async`
mainloop 的起点。

## 为什么从 WMMA 切到底层 MMA

`wmma_tf32` 已经通过横向双 tile、K loop unroll 和 direct store epilogue 做到约
`15 TFLOPS`。继续调 block shape 的收益很小，普通 shared staging 也已经证明退步。

真正高性能的 Tensor Core GEMM 需要控制：

- 每个 lane 持有哪些 A/B/C fragment register。
- shared memory 怎样布局，才能减少 32-bit TF32 fragment load 的 bank conflict。
- global memory 到 shared memory 怎样用 `cp.async` 做 multi-stage pipeline。
- MMA 指令和 load/store 指令怎样交错调度。

WMMA API 会隐藏这些细节，所以这一阶段先用 inline PTX 写最小骨架。

## 当前 skeleton

当前 `mma_sync_tf32` 的结构是：

```text
1 block = 8 warps = 256 threads
1 warp computes one 16x32 C tile
1 block computes 64x64 C
```

每个 warp 内部用四条 `m16n8k8` TF32 MMA 指令覆盖一个 `16x32` 输出 tile：

```text
slice 0: C[16x8] += A[16x8] * B0[8x8]
slice 1: C[16x8] += A[16x8] * B1[8x8]
slice 2: C[16x8] += A[16x8] * B2[8x8]
slice 3: C[16x8] += A[16x8] * B3[8x8]
```

这样 A fragment 在四个 N 方向 slice 之间复用，保留了 WMMA 路线里有效的
“横向扩展、复用 A”思想。

## 第一轮优化：16x32 warp tile

最小 skeleton 初版是每 warp 计算一个 `16x16` C tile，对应两条 `m16n8k8`
MMA 指令。实测只有：

```text
custom,mma_sync_tf32,1024,1024,1024,0.18816,11413.1,0,0
```

这说明底层 MMA skeleton 已经跑通，但还没有充分摊薄 A fragment load 和 epilogue
开销。因此第一轮优化改成：

```text
warp output: 16x32
per K tile: load A once, load four B fragments, issue four m16n8k8 MMA
```

同时为 benchmark 默认的 `alpha=1,beta=0` 添加 direct global store epilogue，避免
通用 epilogue 里的额外 C load 和 scalar multiply/add。

K 方向也沿用 WMMA 主线里有效的 `kKUnroll=4`。这不改变每条 MMA 指令的数学形状，
只是把连续 4 个 `m16n8k8` K tile 放进同一层循环里，减少短循环开销，并给编译器
更多调度空间。

当前 fast path 要求 `K` 是 `kKUnroll * 8 = 32` 的倍数。这样主循环不需要在每个
unroll step 检查 K tail；非 32 倍数问题仍走 scalar fallback，保证 correctness。

同时把每个 lane 固定不变的 A/B 行列 offset 提到 K loop 外。这样内层只根据 `kk0`
生成当前 K tile 的地址，减少重复整数地址计算。

最新测试结果：

```text
cublas,cublasSgemm,1024,1024,1024,0.08704,24672.4,0,0
custom,wmma_tf32,1024,1024,1024,0.144742,14836.6,0,0
custom,mma_sync_tf32,1024,1024,1024,0.143002,15017.2,0,0
```

当前 `mma_sync_tf32` 达到 `15.017 TFLOPS`，约为当次 cuBLAS TF32 的
`60.9%`。如果目标是 cuBLAS 的 `75%`，对应性能约为 `18.50 TFLOPS`，也就是还
需要约 `23.2%` 的提升。这个差距已经不适合继续依赖常量微调或少量地址计算优化。

### Scalar register fragments 失败实验

曾尝试把 `float acc[4]`、`unsigned a_frag[4]`、`unsigned b_frag[2]` 全部改成显式
标量，目的是避免潜在 local memory spill。实测没有收益：

```text
array fragment version:  0.146022 ms, 14706.5 GFLOPS
scalar fragment version: 0.146842 ms, 14624.5 GFLOPS
```

这说明当前瓶颈不在这些小数组的 spill，或者标量化带来的寄存器压力/调度变化抵消了
收益。因此已回退到 array fragment 写法，暂时不继续沿这个方向推进。

## 核心 PTX 指令

```ptx
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
```

含义：

```text
D[16x8] = A[16x8] * B[8x8] + C[16x8]
```

每个 lane 持有：

```text
A: 4 个 .b32 TF32 register
B: 2 个 .b32 TF32 register
C/D: 4 个 .f32 accumulator register
```

当前版本直接从 global memory 按 PTX fragment layout 手工加载这些寄存器，并用：

```ptx
cvt.rna.tf32.f32
```

把 FP32 输入 round 到 TF32 bit representation。

## 重要修正：TF32 不直接使用 ldmatrix

`ldmatrix.sync.aligned.m8n8.shared.b16` 加载的是 16-bit matrix element，适合
FP16/BF16 等 MMA operand。当前 TF32 MMA 的每个 operand element 则占一个 32-bit
register：

```text
A: .b32 x 4 per lane
B: .b32 x 2 per lane
```

因此不能把 FP16 的：

```text
shared -> ldmatrix -> mma.sync
```

直接照搬到 TF32。Ampere TF32 更合适的数据路径是：

```text
FP32 global
    -> cp.async
FP32 shared
    -> regular 32-bit shared load
FP32 register
    -> cvt.rna.tf32.f32
TF32 MMA register
    -> mma.sync
```

这也与 CUTLASS Ampere TF32 mainloop 的基本结构一致：FP32 数据进入 shared，
warp 从 shared 加载 fragment，再执行 FP32 到 TF32 的 transform。

参考：

- [PTX ISA: ldmatrix](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix)
- [CUTLASS Ampere TF32 example](https://github.com/NVIDIA/cutlass/blob/v3.5.1/examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu)
- [CUTLASS multistage mainloop](https://github.com/NVIDIA/cutlass/blob/v3.5.1/include/cutlass/gemm/threadblock/mma_multistage.h)

## 第二条实现：cp.async 双缓冲 mainloop

新增独立 kernel：

```text
mma_sync_tf32_pipeline
```

它保留 direct-load baseline 的计算形状：

```text
CTA output:  64x64
warp output: 16x32
warps/CTA:   8
K stage:     32
stages:      2
```

这一轮故意不同时扩大 warp tile，目的是单独判断数据供给重构是否有效。

### 为什么值得 staging

对于一个 `64x64` CTA 和一个 `K=8` MMA tile，唯一数据量是：

```text
A: 64x8 = 512 floats
B:  8x64 = 512 floats
total:     1024 floats
```

direct-load 版本中 8 个 warp 各自加载 fragment，逻辑加载量是：

```text
A: 8 x 16x8  = 1024 floats
B: 8 x  8x32 = 2048 floats
total:         3072 floats
```

cache 可能减少实际 DRAM transaction，但不能消除这些重复的 warp load instruction、
地址生成和 load pipeline 压力。shared staging 让 CTA 只协作加载一份 A/B tile，
然后由多个 warp 复用。

### Shared A：stride 36 padding

每个 stage 的 A layout：

```text
shared_a[64][36]
```

逻辑数据仍然只有 `64x32`，额外 4 个 float 是 padding。对于当前 TF32 A fragment
lane mapping，第一组 shared load 的 bank 是：

```text
bank = (row * 36 + k) % 32
     = group_id * 4 + thread_id_in_group
     = lane_id
```

其余三个 A fragment load 也保持同样的一 lane 一 bank 结构。stride 36 同时是
16-byte 的整数倍，不会破坏 `cp.async` 的 `float4` destination alignment。

### Shared B：XOR swizzle

B stage 的逻辑形状是：

```text
shared_b[32][64]
```

写入和读取都使用：

```text
physical_col = logical_col ^ ((local_k & 3) << 3)
```

这个 swizzle 只交换 column vector group，不打散一个 `float4` 内的 4 个元素：

- global -> shared 仍然可以使用连续 16-byte `cp.async`。
- B fragment 中 `(thread_id_in_group, group_id)` 的组合被映射到不同 bank。
- `logical_col` 的 bit 5 不变，因此左右两个 `32` 列 warp tile 不会互相覆盖。

### 双缓冲顺序

```text
prefetch stage 0
wait + __syncthreads()

for each K=32 stage:
    issue cp.async for next stage
    load current shared fragments
    convert FP32 -> TF32
    issue mma.sync
    wait next stage
    __syncthreads()
    swap stage
```

双缓冲 shared memory 用量约为：

```text
A: 2 x 64 x 36 x 4 bytes = 18 KiB
B: 2 x 32 x 64 x 4 bytes = 16 KiB
total:                       34 KiB
```

### Fast path 与 correctness

pipeline fast path 要求：

```text
完整 64x64 CTA tile
K % 32 == 0
N % 4 == 0
```

这些条件保证 global source 和 shared destination 都满足 `float4/cp.async` 对齐要求。
边界 block、K tail 或非对齐问题仍由每个 warp 的 FP32 scalar fallback 处理。

correctness cases 新增：

```text
M=64, N=64, K=32, alpha=0.75, beta=0.25
```

它会实际进入 pipeline mainloop，并覆盖通用 alpha/beta epilogue，而不是只测试 fallback。

## 待测试与决策门槛

先运行：

```bash
./scripts/run_correctness.sh
KERNEL=mma_sync_tf32_pipeline M=1024 N=1024 K=1024 \
  WARMUP=5 ITERS=20 ./scripts/run_benchmark.sh
```

收到结果后按以下规则推进：

```text
< 15.0 TFLOPS:
    pipeline/layout 存在明显问题，先 profile，不扩大 warp tile

15.0 ~ 16.5 TFLOPS:
    检查 shared bank conflict、long scoreboard、寄存器和 active warps

> 16.5 TFLOPS:
    数据供给路线成立，进入 32x32 warp tile，同时复用 A/B fragment

>= 18.5 TFLOPS:
    达到约 75% cuBLAS，优先完成 profiling、结果归档和面试文档
```

这一阶段的目标不是保证第一版立即达到 75%，而是用一次结构清晰的实验判断：

```text
消除 CTA 内重复 global fragment load
+ bank-aware shared layout
+ cp.async overlap
```

能否突破 direct-load 路线约 `15 TFLOPS` 的上限。
