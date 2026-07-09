# Step 1: Shared Memory 初步观察

同一个 block 内的线程可以共享 shared memory。直觉上，如果 block 内线程先协作把数据从 global memory 搬到 shared memory，后面计算时复用 shared memory，就应该能减少 global memory 访问。

这一步先不做 tile，只做一个学习版实现：

- 算出当前 block 负责的 C 的 row 范围和 col 范围。
- block 内线程协作加载这些 row 对应的 A 数据。
- block 内线程协作加载这些 col 对应的 B 数据。
- 每个线程再从 shared memory 中计算自己的 C 元素。

实际观察下来，这个版本没有变快，矩阵大一点时反而更慢。

## 数据量观察

这次实验让我意识到：不 tile 的情况下，shared memory 版本确实会减少每个线程承担的 global memory 搬运量，但每个线程搬得少不等于整个 kernel 一定更快。

在 naive kernel 里，每个线程负责一个 `C(row, col)`，所以每个线程都会自己从 global memory 读取：

- A 的 `K` 个数据：`A(row, 0:K)`
- B 的 `K` 个数据：`B(0:K, col)`

也就是在 naive 版本里，一个线程为了算一个 C 元素，自己要搬运大概 `2K` 个 float。

一个 block 里如果有 `block_rows * block_cols` 个线程，那么 naive 版本从理论上看，一个 block 的 global memory 读取量大概是：

```text
naive global loads per block
= block_rows * block_cols * (K + K)
= 2 * block_rows * block_cols * K
```

这里会有重复读取。例如同一个 block 里，同一行的多个线程会重复读取同一段 A；同一列的多个线程会重复读取同一段 B。硬件 cache 可能会缓解这个问题，但从 kernel 代码的访问模式看，确实存在重复加载。

从单个线程承担的搬运量看，naive 是：

```text
naive global loads per thread
= K + K
= 2K floats
```

在 no-tile shared memory 版本里，逻辑变成了：

- 先算出当前 block 负责的 row 范围和 col 范围。
- block 内线程协作加载这些 row 对应的 A 数据。
- block 内线程协作加载这些 col 对应的 B 数据。
- 每个线程不再直接从 global memory 读完整的 A/B，而是从 shared memory 里取数据计算。

这时一个 block 只需要从 global memory 加载：

```text
A 需要加载 block_rows * K 个 float
B 需要加载 K * block_cols 个 float
```

所以 no-tile shared memory 版本的理论 global memory 读取量是：

```text
shared global loads per block
= block_rows * K + K * block_cols
= (block_rows + block_cols) * K
```

如果 `block_rows = block_cols = 8`，那么：

```text
naive  = 2 * 8 * 8 * K = 128K floats
shared = (8 + 8) * K   = 16K floats
```

也就是说，按整个 block 的理论 global memory load 数量算，这个 no-tile shared memory 版本大概减少了 `8x` 的 global memory 读取。

更贴近这次观察的是单个线程承担的搬运量。shared memory 版本中，block 内所有线程协作搬这 `16K` 个 float。当前 `8x8` block 一共有 64 个线程，所以平均到每个线程：

```text
shared global loads per thread
= 16K / 64
= K / 4 floats
```

而 naive 里每个线程是：

```text
naive global loads per thread
= 2K floats
```

所以从单线程搬运负担看：

```text
naive / shared
= 2K / (K / 4)
= 8x
```

也就是说，这个 shared memory 版本把“每个线程自己搬 A 和 B 各 K 个数据”，变成了“block 内线程一起搬其他线程也需要的一部分数据”。平均下来，单个线程承担的 global memory 搬运量确实明显下降。

所以 shared memory 版本不是没有减少数据搬运量，也不是只改变了搬运形式。更准确地说，它通过 block 内协作，把每个线程独立承担的 `2K` global load，变成了整个 block 共同承担 A 行和 B 列的加载；平均到单个线程，搬运量下降了。

这个变化只有在数据能被充分复用时才划算。如果只是把数据从 global memory 搬到 shared memory，再从 shared memory 读出来，但是复用不够多，那它更像是多加了一个中转站。

这次结果变慢，说明“单个线程搬得少”还不够。额外开销和限制包括：

- global memory 到 shared memory 的搬运。
- shared memory 到 register 的读取。
- block 内线程需要 `__syncthreads()` 等待数据加载完成。
- shared memory 占用很大，`K=1024`、`8x8` block 时每个 block 需要约 64KB shared memory。
- shared memory 占用大导致每个 SM 上能同时驻留的 block 变少，occupancy 下降。
- 当前 block 只有 `8x8 = 64` 个线程，也就是 2 个 warp，occupancy 和延迟隐藏能力都比较弱。
- naive 版本虽然代码上重复读 global memory，但 L1/L2 cache 可能已经帮它复用了一部分数据。

因此，从单个线程承担的 global memory 读取量上看，这个 no-tile shared memory 版本是减少了搬运量的；从整个 block 的理论 global memory 读取量看，它也减少了重复读取。但从执行流程上看，它额外引入了 shared memory staging、同步开销，并且因为 shared memory 占用太大降低了 occupancy，所以最终性能反而更差。

原因大概是：不做 K 维度 tile 时，每个 block 都要一次性把完整的 A 行和 B 列搬进 shared memory。虽然这减少了重复 global memory load，但 shared memory 占用太大，block 驻留数太少，同步和中转开销也比较明显，所以收益没有转化成实际性能。

## 加入 K Tile 后的结果

后面加了一个基础 K-tiled shared memory 版本：`shared_k_tiled`。这个版本每个 block 计算一个 `16x16` 的 C 输出块，并且沿 K 维度分阶段加载：

```text
A tile: 16 x 16
B tile: 16 x 16
```

它不再一次性把完整的 A 行和 B 列搬进 shared memory，而是每轮只沿 K 方向搬一个小切片，算完这一段 partial sum 后再进入下一个 K tile。

当前这个教学版有一个重要前提：

```text
blockDim.x == blockDim.y == kTileK == 16
```

在这个前提下，每轮需要加载：

```text
A chunk: blockDim.y x kTileK = 16 x 16 = 256 elements
B chunk: kTileK x blockDim.x = 16 x 16 = 256 elements
```

而一个 block 正好也是：

```text
blockDim.y x blockDim.x = 16 x 16 = 256 threads
```

所以代码可以简单写成：

```text
thread(y, x) loads A[block_row + y, k0 + x]
thread(y, x) loads B[k0 + y, block_col + x]
```

也就是每个线程每轮加载 1 个 A 元素和 1 个 B 元素。这个写法依赖上面的尺寸关系。如果以后修改 block 大小或者 `kTileK`，就不能继续假设每个线程刚好加载一个元素，需要改成用线性 `tid` 循环分配加载任务。

在 RTX 3090 上测试 `M=N=K=1024`，结果如下：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.115302,18624.8,0,0
custom,naive,1024,1024,1024,0.991795,2165.25,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.991846,2165.14,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.44481,394.409,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.657254,3267.36,0.000102997,3.59416e-05
```

可以看到：

```text
shared_k_tiled vs naive:
0.991795 / 0.657254 ~= 1.51x

shared_k_tiled vs no-tile shared:
5.44481 / 0.657254 ~= 8.28x
```

这个结果说明：shared memory 的收益要和合理的 K 方向 tiling 绑定起来。no-tile shared memory 虽然减少了单个线程承担的 global memory 加载量，但 shared memory 占用和同步开销太大，性能反而变差。加入 K tile 后，每轮 shared memory 用量变小，block 更容易驻留，A/B 的 K 切片也能被 block 内线程复用，所以性能相对 naive 有明显提升。

结论：shared memory 本身不是自动加速器。它真正发挥作用的方式是：把 global memory 中会被重复使用的数据，按 K 方向切片搬进 shared memory，让 block 内线程在较小的 shared memory 工作集上复用数据。当前 `shared_k_tiled` 已经完成了这个阶段的基本验证。
