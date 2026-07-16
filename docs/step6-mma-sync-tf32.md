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
1 warp computes one 16x16 C tile
1 block computes 64x32 C
```

每个 warp 内部用两条 `m16n8k8` TF32 MMA 指令覆盖一个 `16x16` 输出 tile：

```text
left  half: C[16x8]  += A[16x8] * B_left[8x8]
right half: C[16x8]  += A[16x8] * B_right[8x8]
```

这样 A fragment 在左右两个半 tile 之间复用，保留了 WMMA 路线里有效的
“横向扩展、复用 A”思想。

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
