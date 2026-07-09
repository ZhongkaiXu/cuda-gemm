# Step 3: Double Buffering

这一阶段先在 `shared_thread_tiled` 的基础上加入 double buffering。

当前新增 kernel：

```text
shared_thread_tiled_double_buffer
```

它保持前一阶段的计算形状不变：

```text
C output block: 32 x 32
thread tile: 2 x 2
threads per block: 16 x 16 = 256
K tile: 32
```

变化只在 shared memory 组织方式上。

## 原来的单 buffer

`shared_thread_tiled` 每轮 K tile 的流程是：

```text
load A/B tile k0 into shared memory
__syncthreads()
compute tile k0
__syncthreads()
```

只有一份 shared memory：

```cpp
shared_a[32][32]
shared_b[32][32]
```

所以每一轮加载新 tile 时，都会覆盖上一轮的 shared memory。

## Double buffer 的结构

double buffering 准备两份 shared memory：

```cpp
shared_a[2][32][32]
shared_b[2][32][32]
```

也就是两个 buffer：

```text
buffer 0
buffer 1
```

每轮通过 `current_buffer` 和 `next_buffer` 交换：

```text
current_buffer = 0
next_buffer = current_buffer ^ 1
```

这样当前 tile 和下一轮 tile 可以放在不同的 shared buffer 里。

## 当前同步版流程

当前实现还没有用 `cp.async`，所以 global memory 到 shared memory 的加载仍然是普通同步 load。

流程大概是：

```text
load tile 0 into buffer 0
__syncthreads()

for each k tile:
    load next tile into another buffer
    __syncthreads()

    compute current tile
    __syncthreads()

    swap current buffer
```

这个版本主要是为了理解 ping-pong buffer 的结构。因为加载 next tile 仍然是同步完成的，所以它不一定比 `shared_thread_tiled` 更快，甚至可能因为 shared memory 用量翻倍、同步结构变化而更慢。

## 为什么还要做这个版本

真实有意义的 double buffering 通常要和 `cp.async` 绑定：

```text
async copy next tile
compute current tile
wait next tile ready
swap buffer
```

也就是说，`cp.async` 版本里，加载下一轮 tile 的 global memory latency 可以和当前 tile 的计算重叠。

当前同步版先把代码结构搭出来，下一步只需要把：

```text
load next tile into another buffer
```

替换成 async copy pipeline，就更容易理解。

## 预期

这个同步 double-buffer kernel 不应该被当成最终优化版本。它的作用是：

- 验证双 buffer 的索引和边界处理是正确的。
- 给后续 `cp.async` 版本提供清晰结构。
- 和 `shared_thread_tiled` 做 benchmark 对照，观察 shared memory 用量翻倍和同步结构变化的影响。

测试命令：

```bash
./scripts/run_correctness.sh
KERNEL=shared_thread_tiled_double_buffer ./scripts/run_benchmark.sh
```

