# Step 2: Thread/Register Tiling 计划

Step 1 已经验证了 shared memory 的基本作用：只用 shared memory 不一定快，但沿 K 维度做 tile 后，性能相对 naive 有明显提升。

下一步的重点不再只是“把数据搬进 shared memory”，而是提高每个线程的计算量和数据复用。也就是做 thread/register tiling。

## 当前 shared_k_tiled 的问题

当前 `shared_k_tiled` 是教学版：

- 每个 block 计算一个 `16x16` 的 C 输出块。
- 每个 thread 只计算一个 C 元素。
- 每个 thread 每轮从 shared memory 读取一行 A tile 和一列 B tile。
- 每个 thread 只有一个 accumulator：`float acc`。
- 它隐含 `blockDim.x == blockDim.y == kSharedKTileK`，所以每个线程刚好加载 1 个 A 元素和 1 个 B 元素。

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
K tile: 32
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

## K tile 从 16 改到 32

当前这一步先不改每个线程负责的输出大小，仍然保持 `2x2`。只把 `shared_thread_tiled` 的 K tile 从 `16` 改成 `32`：

```text
C output block: 32 x 32
thread tile: 2 x 2
threads per block: 16 x 16 = 256
K tile: 32
```

这个实验主要想观察：每轮搬进 shared memory 的 K 切片变大以后，K 方向循环的轮数会减少，`__syncthreads()` 的次数也会减少。

对应代价是：每轮 shared memory 工作集变大。

```text
A shared chunk: 32 x 32 = 1024 floats
B shared chunk: 32 x 32 = 1024 floats
total shared memory = 2048 floats = 8 KB
```

和 `K tile = 16` 相比，shared memory 从 4 KB 增加到 8 KB，但仍然不算很大。每轮中，256 个线程协作加载 A/B，所以平均每个线程加载：

```text
A: 1024 / 256 = 4 floats
B: 1024 / 256 = 4 floats
```

也就是每个线程每轮从 global memory 搬 `8` 个 float，然后在这一轮里更新自己的 `2x2` accumulators。这个版本是否更快要靠 benchmark 判断：它减少了同步轮数，但也增加了每轮加载任务和 shared memory 访问跨度。

实际在 `1024 x 1024 x 1024` 方阵上测试后，`Ktile=32` 的 `shared_thread_tiled` 有明显提升：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,0.115096,18658.2,0,0
custom,naive,1024,1024,1024,0.97792,2195.97,0.000102997,3.59416e-05
custom,thread_tiled_skeleton,1024,1024,1024,0.97792,2195.97,0.000102997,3.59416e-05
custom,shared_tiled_skeleton,1024,1024,1024,5.06716,423.804,0.000102997,3.59416e-05
custom,shared_k_tiled,1024,1024,1024,0.63447,3384.69,0.000102997,3.59416e-05
custom,shared_thread_tiled,1024,1024,1024,0.315443,6807.83,0.000102997,3.59416e-05
```

这次结果里，`shared_thread_tiled` 达到 `6807.83 GFLOPS`。相比 `shared_k_tiled` 的 `3384.69 GFLOPS`，大约提升到 2 倍；相比之前 `Ktile=16` 的 `shared_thread_tiled`，也提升了大约 `1000 GFLOPS`。

这个观察说明：当前 `2x2` thread tile 的基础上，把 K tile 从 16 扩到 32 是有效的。原因大概率是每个 block 沿 K 方向的轮数减少了一半，所以 `__syncthreads()` 次数减少，同时每轮 shared memory 工作集仍然只有 8 KB，没有明显压垮 occupancy。

但这个提升不代表 K tile 可以一直无脑变大。继续增大 K tile 会增加每轮 cooperative loading 的工作量、shared memory 占用和 shared memory 访问跨度。后续如果继续试 `Ktile=64`，应该作为单独实验记录，而不是直接认为越大越好。

## Shared memory padding 尝试

在 `Ktile=32` 后，`shared_thread_tiled` 里的 shared memory 逻辑形状是：

```text
shared_a: 32 rows x 32 K
shared_b: 32 K x 32 cols
```

因为第二维刚好是 `32`，也就是 row stride 是 32 个 float。shared memory bank 也是按地址分布的，这种 32 stride 的布局在某些访问模式下容易让同一个 warp 的多个线程访问到相同 bank，从而产生 bank conflict。

所以这里做过一个很小的实验：逻辑 tile 不变，但物理 shared memory 的第二维加 1 个 padding：

```cpp
__shared__ float shared_a[32][32 + 1];
__shared__ float shared_b[32][32 + 1];
```

代码里访问仍然是：

```cpp
shared_a[local_row][local_k]
shared_b[local_k][local_col]
```

也就是说，计算逻辑、global memory 加载数量、每个 block 覆盖的输出范围都没有变化。变化的只是 shared memory 中相邻两行的起始地址错开了 1 个 float，让 stride 从 32 变成 33。

实际测试后，这个版本性能退步很多：原先大约是 `7800 GFLOPS`，加 padding 后只有大约 `4000 GFLOPS`，所以代码回退到不加 padding 的 `32 x 32` shared memory layout。

这个结果说明：不能只看到 stride 是 32 就直接判断 padding 一定有收益。bank conflict 要结合具体 warp 内线程访问模式来看。当前 kernel 里，A/B 的 shared memory 访问可能原本已经能被 broadcast、缓存或访问模式本身较好地处理；加 padding 反而改变了地址模式，增加了额外的 shared memory 跨度和调度压力。

结论：这个阶段先不做 shared memory padding。下一步更值得看的方向是 global memory cooperative loading 是否足够合并，以及能不能用更明确的 vectorized load 或 load pattern 重排来减少 global memory 指令数量。

## Float4 cooperative loading

padding 退步后，下一步改的是 global memory 到 shared memory 的搬运方式。当前 `shared_thread_tiled` 每轮要加载：

```text
A tile: 32 x 32 = 1024 floats
B tile: 32 x 32 = 1024 floats
```

原来的写法是按元素标量加载。虽然所有线程协作加载，但从代码层面看，每个 float 都是一条独立的 scalar load/store。

现在尝试用 `float4` 做 vectorized load：

```text
每个线程加载 1 个 float4 = 4 个连续 float
```

对于 A，矩阵是 row-major，`A[row][k]` 沿 K 方向连续，所以 A 的 vectorized load 按同一行上的连续 4 个 K 元素加载：

```text
A[global_row, global_k : global_k + 4)
```

对于 B，矩阵也是 row-major，`B[k][col]` 沿 col 方向连续，所以 B 的 vectorized load 按同一 K 行上的连续 4 个 col 元素加载：

```text
B[global_k, global_col : global_col + 4)
```

这样在 `32 x 32` tile 下：

```text
A: 1024 floats = 256 float4
B: 1024 floats = 256 float4
threads per block = 256
```

所以在完整的 `1024 x 1024 x 1024` benchmark 里，理想情况下每个线程每轮刚好搬 1 个 A 的 `float4` 和 1 个 B 的 `float4`。

代码里仍然保留了边界 fallback：如果遇到矩阵边界，或者地址不是 16-byte 对齐，就退回 4 次 scalar load，并且越界位置填 0。这样 correctness 里的非整除尺寸仍然可以跑。

这个实验主要观察 global memory 指令数量和 load efficiency 是否改善。如果性能提升，说明 cooperative loading 的标量搬运开销确实比较明显；如果没有提升，可能说明编译器/硬件已经把原来的访问合并得不错，或者瓶颈已经转移到 shared memory 读取、寄存器/occupancy、指令调度等位置。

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
