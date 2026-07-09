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

