# Step 4: cp.async

这一阶段在同步 double-buffer 的基础上加入 `cp.async`。

新增 kernel：

```text
shared_thread_tiled_cp_async
```

它保持前一阶段的计算形状：

```text
C output block: 32 x 32
thread tile: 2 x 2
threads per block: 16 x 16 = 256
K tile: 32
```

## 和同步 double buffer 的区别

同步 double buffer 的流程是：

```text
load next tile into next buffer
__syncthreads()
compute current tile
__syncthreads()
swap buffer
```

这里的 load 是普通 global load，所以不能真正隐藏 global memory latency。

`cp.async` 版本变成：

```text
cp.async next tile into next buffer
compute current tile
cp.async.wait_group
__syncthreads()
swap buffer
```

也就是先发起 next tile 的异步 copy，然后当前线程继续做 current tile 的计算。等 current tile 算完，再等待 next tile copy 完成。

## 代码结构

当前代码里新增了几个 helper：

```cpp
cp_async_copy_16b(...)
cp_async_commit_group()
cp_async_wait_all()
load_thread_tile_to_shared_cp_async(...)
```

`cp.async` 每次搬 16 bytes，也就是 4 个 `float`：

```text
1 cp.async = 16B = float4
```

所以 A/B 的加载方式仍然沿用前面的 `float4` 思路：

```text
A: A[row, k : k + 4)
B: B[k, col : col + 4)
```

## 为什么还保留 fallback

`cp.async` 版本要求源地址和目标地址适合 16B copy。对于 benchmark 常用的 `1024 x 1024 x 1024` 方阵，这通常没问题。

但 correctness 里有非整除尺寸，例如：

```text
31 x 17 x 23
64 x 65 x 33
```

这些尺寸会遇到边界 tile。为了保证 correctness，代码里保留了 fallback：

```text
完整 16B 对齐且不越界 -> cp.async
否则 -> scalar load/store，并且越界位置填 0
```

这样同一个 kernel 可以同时跑大尺寸 benchmark 和小尺寸 correctness。

## 当前 pipeline

当前实现流程：

```text
async load tile 0 into buffer 0
wait tile 0
__syncthreads()

for each k tile:
    async load next tile into next buffer
    compute current buffer
    wait next tile
    __syncthreads()
    swap buffer
```

注意：这还是一个比较基础的 `cp.async` pipeline。后续可以继续优化：

- 使用更多 stage。
- 减少不必要的 `__syncthreads()`。
- 调整每个 thread 发起的 async copy 数量。
- 配合 warp-level tiling 或 Tensor Core。

## 测试

```bash
./scripts/run_correctness.sh
KERNEL=shared_thread_tiled_cp_async ./scripts/run_benchmark.sh
```

对照组：

```bash
KERNEL=shared_thread_tiled ./scripts/run_benchmark.sh
KERNEL=shared_thread_tiled_double_buffer ./scripts/run_benchmark.sh
KERNEL=shared_thread_tiled_cp_async ./scripts/run_benchmark.sh
```

预期上，`cp.async` 版本应该比同步 double buffer 更有机会提升；但实际收益取决于当前 kernel 是否真的受 global memory latency 限制，以及 compute current tile 的时间是否足够覆盖 next tile 的 copy。

## 实测结果：2x2 thread tile

在 `1024 x 1024 x 1024` 方阵上测试：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.114739,18716.2,0,0
custom,naive,1024,1024,1024,0.978739,2194.13,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.978688,2194.25,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.33458,402.559,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.634573,3384.14,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.217344,9880.57,0.000102997,3.59416e-05
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.222618,9646.51,0.000102997,3.59416e-05
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.216934,9899.23,0.000102997,3.59416e-05
```

这次 `shared_thread_tiled_cp_async` 达到 `9899.23 GFLOPS`。

和几个版本对比：

```text
vs shared_thread_tiled:               9880.57 -> 9899.23 GFLOPS，约 +0.19%
vs shared_thread_tiled_double_buffer: 9646.51 -> 9899.23 GFLOPS，约 +2.62%
```

这个提升很小，说明当前基础 `cp.async` pipeline 没有带来明显收益。可能原因：

- 当前 kernel 可能已经不是明显的 global-memory-latency bound。
- 每个 K tile 的计算量还不够大，难以充分覆盖 next tile 的 copy。
- 当前实现只有很基础的一层 async group，pipeline 还比较浅。
- 仍然保留了 `__syncthreads()`，同步开销没有明显减少。
- `cp.async` 指令本身和 fallback/地址判断也会增加一些指令开销。

这个结果说明：`cp.async` 路线能跑通，但当每个线程仍然只计算 `2x2` 输出时，current tile 的计算量可能不够大，难以充分覆盖 next tile 的 async copy。

## 实测结果：cp.async + 4x4 thread tile

随后只修改 `shared_thread_tiled_cp_async`：保持 block 覆盖 `32x32` 输出不变，把每个线程负责的输出从 `2x2` 增加到 `4x4`。

```text
C output block: 32 x 32
thread tile: 4 x 4
threads per block: 8 x 8 = 64
K tile: 32
```

新的测试结果：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.114432,18766.5,0,0
custom,naive,1024,1024,1024,0.978278,2195.17,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.978125,2195.51,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.35245,401.215,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.749261,2866.14,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.243558,8817.12,0.000102997,3.59416e-05
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.22016,9754.2,0.000102997,3.59416e-05
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.210944,10180.3,0.000102997,3.59416e-05
```

这次 `shared_thread_tiled_cp_async` 达到 `10180.3 GFLOPS`，第一次突破 `10000 GFLOPS`。

和当前对照版本相比：

```text
vs shared_thread_tiled:               8817.12 -> 10180.3 GFLOPS，约 +15.46%
vs shared_thread_tiled_double_buffer: 9754.2  -> 10180.3 GFLOPS，约 +4.37%
```

这个结果验证了一个重要观察：`cp.async` 需要足够的 current tile 计算量，才更可能把 next tile 的 copy latency 藏起来。之前 `2x2` 时计算量太少，async copy 和普通 load 差别不明显；改成 `4x4` 后，每个线程维护 16 个 accumulator，current tile 计算更重，pipeline 更容易发挥作用。

当然，`4x4` 也会增加寄存器压力、减少 block 内线程数和 warp 数，所以它不是无条件更好。当前结果说明：在这个 `32x32 output block + Ktile=32 + cp.async double buffer` 组合下，`4x4` 是有效的。

## 实测结果：cp.async + 2x4 thread tile

随后继续只修改 `shared_thread_tiled_cp_async`，保持：

- C output block 仍然是 `32x32`。
- K tile 仍然是 `32`。
- cp.async double buffer 结构不变。
- `shared_thread_tiled` 和 `shared_thread_tiled_double_buffer` 仍然保持 `2x2`。

这次把 cp.async kernel 的 per-thread tile 从 `4x4` 改成 `2x4`：

```text
C output block: 32 x 32
thread tile: 2 x 4
threads per block: 16 x 8 = 128
CUDA blockDim: 8 x 16
K tile: 32
```

新的测试结果：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.114483,18758.1,0,0
custom,naive,1024,1024,1024,0.978125,2195.51,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.978227,2195.28,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.34436,401.823,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.748952,2867.32,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.243712,8811.56,0.000102997,3.59416e-05
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.220058,9758.73,0.000102997,3.59416e-05
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.202955,10581.1,0.000102997,3.59416e-05
```

这次 `shared_thread_tiled_cp_async` 达到 `10581.1 GFLOPS`，比之前的 `4x4` 版本继续提升。

和当前对照版本相比：

```text
vs shared_thread_tiled:               8811.56 -> 10581.1 GFLOPS，约 +20.08%
vs shared_thread_tiled_double_buffer: 9758.73 -> 10581.1 GFLOPS，约 +8.43%
vs cp.async 4x4:                      10180.3 -> 10581.1 GFLOPS，约 +3.94%
```

这个结果说明：当前 kernel 不只是需要“更大的 per-thread compute”，还需要在 per-thread compute、寄存器压力、block 内 warp 数之间找到平衡。

`4x4` 相比 `2x2` 的提升说明，增加每个线程的 accumulator 数量可以提高 arithmetic intensity，让 current tile 的计算更容易覆盖 next tile 的 cp.async copy latency。但 `4x4` 只有：

```text
32x32 output / 4x4 per thread = 8x8 threads = 64 threads = 2 warps
```

这会带来两个潜在问题：

- 每个线程有 `16` 个 accumulator，寄存器压力更高。
- 每个 block 只有 `2` 个 warp，调度器可切换的 warp 较少，隐藏延迟的能力有限。

`2x4` 则变成：

```text
32x32 output / 2x4 per thread = 16x8 threads = 128 threads = 4 warps
```

它的特点是：

- 每个线程只有 `8` 个 accumulator，寄存器压力比 `4x4` 小。
- 每个 block 有 `4` 个 warp，比 `4x4` 版本多一倍，更有利于 warp scheduler 隐藏延迟。
- 每个线程每个 K tile 的 FMA 数从 `4x4x32 = 512` 降到 `2x4x32 = 256`，但 block 总计算量不变，且更分散到更多线程上。
- cooperative loading 中，每个线程发起的 cp.async 数量也减少；对于 `32x32` A/B tile，`4x4` 时 `64` 线程平均每人搬 A/B 各 `4` 个 `float4`，`2x4` 时 `128` 线程平均每人搬 A/B 各 `2` 个 `float4`。

因此，`2x4` 在这个实验中可能更好地平衡了：

```text
足够的计算量
+ 较低的寄存器压力
+ 更多 warp/block
+ 更分散的 cp.async issue 压力
```

当前观察：

- `2x2`：计算量偏薄，cp.async 收益不明显。
- `4x4`：计算量足够，但可能牺牲了 warp 数和寄存器压力。
- `2x4`：在当前 `32x32 output block + Ktile=32 + cp.async double buffer` 组合下更均衡，暂时是这条 FP32 CUDA core 路线里的最好结果。

## 实测结果：cp.async + 4x2 thread tile

继续保持 `32x32 output block + Ktile=32 + cp.async double buffer` 不变，只把 cp.async kernel 的 per-thread tile 从 `2x4` 改成对称的 `4x2`：

```text
C output block: 32 x 32
thread tile: 4 x 2
threads per block: 8 x 16 = 128
CUDA blockDim: 16 x 8
K tile: 32
```

新的测试结果：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.11433,18783.3,0,0
custom,naive,1024,1024,1024,0.975206,2202.08,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.975206,2202.08,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,4.85929,441.934,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.631603,3400.05,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.2176,9868.95,0.000102997,3.59416e-05
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.21888,9811.24,0.000102997,3.59416e-05
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.171469,12524,0.000102997,3.59416e-05
```

这次 `shared_thread_tiled_cp_async` 达到 `12524 GFLOPS`，相比 `2x4` 继续明显提升。

和当前对照版本相比：

```text
vs shared_thread_tiled:               9868.95 -> 12524 GFLOPS，约 +26.90%
vs shared_thread_tiled_double_buffer: 9811.24 -> 12524 GFLOPS，约 +27.65%
vs cp.async 2x4:                      10581.1 -> 12524 GFLOPS，约 +18.36%
vs cp.async 4x4:                      10180.3 -> 12524 GFLOPS，约 +23.02%
```

这个结果进一步说明，当前性能对 thread tile 的形状非常敏感。`2x4` 和 `4x2` 有相同的 accumulator 数量：

```text
2x4 = 8 accumulators/thread
4x2 = 8 accumulators/thread
```

也有相同的线程数和 warp 数：

```text
32x32 output / 8 outputs per thread = 128 threads = 4 warps
```

但 `4x2` 明显更快，说明差异很可能来自线程块形状和 shared memory 访问模式，而不是单纯的计算量。

`4x2` 的 CUDA blockDim 是：

```text
blockDim.x = 16
blockDim.y = 8
```

相比 `2x4` 的：

```text
blockDim.x = 8
blockDim.y = 16
```

`4x2` 让 warp 内线程在 x/列方向上覆盖更多位置。当前 shared memory 中：

```text
shared_a[row][kk]
shared_b[kk][col]
```

计算时每个线程从 `shared_a` 取 4 个行方向元素，从 `shared_b` 取 2 个列方向元素。这个形状可能更适合当前 row-major shared layout 和 warp lane 排布：

- `4x2` 仍然保留 8 accumulator/thread，寄存器压力不像 `4x4` 那么高。
- `4x2` 保留 128 threads/block，比 `4x4` 的 64 threads/block 有更多 warp 可调度。
- 相比 `2x4`，`4x2` 在 M 方向复用更多 A 元素，在 N 方向只取 2 个 B 元素，可能减少了某些 shared memory 访问压力或改善了 warp 内访问形状。
- `blockDim.x=16` 也可能比 `blockDim.x=8` 更适合当前 cooperative loading / compute 的 lane 分布。

当前最重要的观察是：

```text
2x2  -> cp.async overlap 不够明显
4x4  -> 计算更厚，但 warp 数少、寄存器压力高
2x4  -> 128 threads/4 warps 后明显更均衡
4x2  -> 同样 128 threads/4 warps，但访问形状更好，达到当前最好结果
```

因此，当前 FP32 CUDA core 路线的最佳配置暂时更新为：

```text
shared_thread_tiled_cp_async
C output block: 32 x 32
K tile: 32
thread tile: 4 x 2
CUDA blockDim: 16 x 8
performance: 12524 GFLOPS
```

## 实测结果：cp.async + 8x2 thread tile

接着尝试把 M 方向 thread tile 继续加厚，从 `4x2` 改成 `8x2`：

```text
C output block: 32 x 32
thread tile: 8 x 2
threads per block: 4 x 16 = 64
CUDA blockDim: 16 x 4
K tile: 32
```

测试结果：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.114586,18741.3,0,0
custom,naive,1024,1024,1024,0.978534,2194.59,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.97879,2194.02,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.33693,402.382,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.748954,2867.31,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.243558,8817.12,0.000102997,3.59416e-05
custom,shared_thread_tiled_double_buffer,1024,1024,1024,0.218624,9822.73,0.000102997,3.59416e-05
custom,shared_thread_tiled_cp_async,1024,1024,1024,0.21376,10046.2,0.000102997,3.59416e-05
```

`8x2` 只有 `10046.2 GFLOPS`，明显低于 `4x2` 的 `12524 GFLOPS`。

这个退步说明继续加厚 per-thread tile 并不是收益方向。`8x2` 虽然把每线程计算量提高到 `8x2x32 = 512 FMA/thread/Ktile`，但也带来：

- accumulator 从 `8` 个增加到 `16` 个，寄存器压力上升。
- block 从 `128 threads / 4 warps` 降到 `64 threads / 2 warps`，可调度 warp 数减少。
- 每个线程负责的 cp.async copy 数变多，copy issue 压力更集中。

因此保留 `4x2` 作为当前 FP32 CUDA core 路线的最佳配置，后续不继续沿 `8x2` 加厚方向推进。
