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

acc[tm][tn] += A[tm] * B[tn]
```

这样做的目标是：

- 增加每个线程的 arithmetic intensity。
- 提高 shared memory 数据到 register 后的复用。
- 减少“每个输出元素都单独付出一套访存和调度开销”的问题。

## 当前采用版本

当前先采用比较温和的 `2x2` thread tile：

```text
C output block: 32 x 32
thread tile: 2 x 2
threads per block: 16 x 16 = 256
K tile: 16
```

含义是：

- 一个 block 计算 `32x32` 个 C 元素。
- 每个 thread 计算 `2x2` 个 C 元素。
- 所以 block 内需要 `16x16` 个线程。

每个线程负责的输出位置类似：

```text
row0 = block_row + threadIdx.y * 2
col0 = block_col + threadIdx.x * 2
```

每轮 K tile 内部做：

```text
for kk in 0..TILE_K:
    load A fragment: 2 values
    load B fragment: 2 values
    update 2x2 accumulators
```

最后写回 4 个 C 元素。

## 4x4 尝试

也尝试过把每个线程负责的输出扩大到 `4x4`，并保持 block 覆盖 `32x32` 输出块：

```text
C output block: 32 x 32
thread tile: 4 x 4
threads per block: 8 x 8 = 64
K tile: 16
```

从理论上看，`4x4` 会让每个线程做更多 FMA，并提高寄存器层面的数据复用。但实际 benchmark 观察到性能反而下降，所以当前回退到 `2x2`。

可能原因：

- `4x4` 需要 16 个 accumulator，寄存器压力明显增加。
- 每个 block 只有 `8x8 = 64` 个线程，只有 2 个 warp，延迟隐藏能力可能变弱。
- 每个线程每轮要搬更多 A/B 数据，单线程负担变重。
- 编译器可能没有完全展开/优化局部数组访问，导致寄存器使用和指令调度不理想。

这个观察说明：thread tile 不是越大越好。更大的 register tile 会提高理论 arithmetic intensity，但也会增加寄存器压力、降低 occupancy 或削弱延迟隐藏能力。当前阶段先保留 `2x2`，后续如果要继续尝试更大 tile，应该结合 Nsight Compute 看 register count、occupancy、shared/load 指标。

## 预期

当前 `2x2` 版本不一定马上接近 cuBLAS，但应该能观察到：

- 相比 `shared_k_tiled`，每个线程做更多计算。
- shared memory 里的 A/B 数据被寄存器里的多个 accumulator 复用。
- 性能可能继续提升。

如果性能没有提升，也很正常，需要继续看 occupancy、register 使用量、shared memory bank conflict、访存合并等问题。
