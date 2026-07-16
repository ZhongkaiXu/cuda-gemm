# Step 6: Inline PTX MMA TF32

这一阶段新增一条独立的底层 Tensor Core 路线：`mma_sync_tf32`。它不替换
`wmma_tf32`，而是作为后续 `mma.sync / ldmatrix / shared swizzle / cp.async`
mainloop 的起点。

## 为什么从 WMMA 切到底层 MMA

`wmma_tf32` 已经通过横向双 tile、K loop unroll 和 direct store epilogue 做到约
`15 TFLOPS`。继续调 block shape 的收益很小，普通 shared staging 也已经证明退步。

真正高性能的 Tensor Core GEMM 需要控制：

- 每个 lane 持有哪些 A/B/C fragment register。
- shared memory 怎样布局，才能服务 `ldmatrix` 并减少 bank conflict。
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

## 当前版本不追求性能

这一版故意不做 shared memory staging，也不做 `ldmatrix`。它的目标是：

1. 跑通 inline PTX `mma.sync` correctness。
2. 让每个 lane 的 register fragment layout 在代码里可见。
3. 给下一步 shared memory + `ldmatrix` 留出清晰替换点。

下一步推荐：

```text
global -> shared
shared -> ldmatrix -> register fragment
mma.sync
```

再之后才进入 shared layout swizzle 和 `cp.async` multi-stage pipeline。
