# Step 2: Thread/Register Tiling 计划

Step 1 已经验证了 shared memory 的基本作用：只用 shared memory 不一定快，但沿 K 维度做 tile 后，性能相对 naive 有明显提升。

下一步的重点不再只是“把数据搬进 shared memory”，而是提高每个线程的计算量和数据复用。也就是做 thread/register tiling。

## 当前 shared_k_tiled 的问题

当前 `shared_k_tiled` 是教学版：

- 每个 block 计算一个 `16x16` 的 C 输出块。
- 每个 thread 只计算一个 C 元素。
- 每个 thread 每轮从 shared memory 读取一行 A tile 和一列 B tile。
- 每个 thread 只有一个 accumulator：`float acc`。
- 它隐含 `blockDim.x == blockDim.y == kTileK`，所以每个线程刚好加载 1 个 A 元素和 1 个 B 元素。

这个版本已经比 naive 快，但还有明显问题：

- 每个线程计算量太少。
- 从 shared memory 读出来的数据只服务于一个输出元素。
- register 复用不够。
- block 内线程数量和每线程工作量还不够平衡。

## Step 2 要做什么

Step 2 可以让一个 thread 计算多个 C 元素，例如：

```text
每个 thread 计算 2x2 个 C 元素
```

也就是一个线程不再只有：

```text
acc
```

而是有：

```text
acc00, acc01
acc10, acc11
```

这样每次从 shared memory 读到的 A/B 数据，可以在寄存器里参与多个输出元素的计算。

## 直觉

当前每个线程算一个 C：

```text
load A value
load B value
acc += A * B
```

thread tiling 后，每个线程算多个 C：

```text
load 多个 A value
load 多个 B value

acc00 += A0 * B0
acc01 += A0 * B1
acc10 += A1 * B0
acc11 += A1 * B1
```

这样做的目标是：

- 增加每个线程的 arithmetic intensity。
- 提高 shared memory 数据到 register 后的复用。
- 减少“每个输出元素都单独付出一套访存和调度开销”的问题。

## 建议的第一个版本

先不要做太复杂，可以从这个版本开始：

```text
C output block: 16 x 16
thread tile: 2 x 2
threads per block: 8 x 8 = 64
K tile: 16
```

含义是：

- 一个 block 仍然计算 `16x16` 个 C 元素。
- 但每个 thread 计算 `2x2` 个 C 元素。
- 所以 block 内只需要 `8x8` 个线程。

每个线程负责的输出位置类似：

```text
row0 = block_row + threadIdx.y * 2
row1 = row0 + 1
col0 = block_col + threadIdx.x * 2
col1 = col0 + 1
```

每轮 K tile 内部做：

```text
for kk in 0..TILE_K:
    a0 = shared_a[row0_local][kk]
    a1 = shared_a[row1_local][kk]
    b0 = shared_b[kk][col0_local]
    b1 = shared_b[kk][col1_local]

    acc00 += a0 * b0
    acc01 += a0 * b1
    acc10 += a1 * b0
    acc11 += a1 * b1
```

最后写回 4 个 C 元素。

## 预期

这个版本不一定马上接近 cuBLAS，但应该能观察到：

- 相比 `shared_k_tiled`，每个线程做更多计算。
- shared memory 里的 A/B 数据被寄存器里的多个 accumulator 复用。
- 性能可能继续提升。

如果性能没有提升，也很正常，需要继续看 occupancy、register 使用量、shared memory bank conflict、访存合并等问题。
