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

当前代码已经把 `wmma_tf32` 从单 warp/block 升级为：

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

这一步仍然是学习版：

- 每个 warp 仍然直接从 global memory 用 `load_matrix_sync` 加载 A/B fragment。
- 暂时没有把 A/B tile 先搬到 shared memory。
- 暂时没有 cp.async pipeline。
- 每个 warp 独立计算自己的 `16x16` C tile，warp 之间还没有共享 A/B 数据。

预期上，这个版本应该比单 warp/block 减少一些 block 调度开销，但距离高性能 Tensor Core GEMM 仍有较大空间。下一步重点会是 shared memory staging，让多个 warp 复用同一个 block 内的 A/B tile。
