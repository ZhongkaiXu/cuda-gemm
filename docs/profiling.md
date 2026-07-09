# Profiling Notes

这个项目目前主要用 Nsight Compute CLI 看自定义 CUDA kernel 的瓶颈。

## 快速 profiling

默认 profile 当前主力 kernel：`shared_thread_tiled`。

```bash
./scripts/profile_ncu.sh
```

等价于：

```bash
KERNEL=shared_thread_tiled KERNEL_REGEX=shared_thread_tiled_kernel ./scripts/profile_ncu.sh
```

默认矩阵尺寸是 `1024 x 1024 x 1024`。可以改尺寸：

```bash
M=2048 N=2048 K=2048 ./scripts/profile_ncu.sh
```

默认 `PROFILE_LEVEL=quick`，会看这些 section：

```text
LaunchStats
Occupancy
SpeedOfLight
MemoryWorkloadAnalysis
```

如果要看更细的 warp stall 和 scheduler 信息：

```bash
PROFILE_LEVEL=detail ./scripts/profile_ncu.sh
```

profile 结果会保存到：

```text
results/profiles/
```

可以用 Nsight Compute GUI 打开 `.ncu-rep` 文件。

## ERR_NVGPUCTRPERM

如果看到：

```text
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters
```

说明 Nsight Compute 没有权限读取 GPU performance counters。这不是 kernel 写错，也不是 benchmark 结果异常，而是机器或容器的权限设置限制了 profiling。

注意：在容器里显示 `root` 不代表一定有权限。很多云服务器或租用 GPU 环境会把容器 root 的 `CAP_SYS_ADMIN` 去掉，或者在宿主机 driver 侧禁止非管理员访问 counters。

先检查当前容器是否有 `CAP_SYS_ADMIN`：

```bash
capsh --print | grep cap_sys_admin
```

如果输出里没有 `cap_sys_admin`，容器内通常没法自己修，需要宿主机启动容器时加：

```bash
--cap-add=SYS_ADMIN
```

或者让服务商在宿主机上开放 NVIDIA GPU performance counters。

如果你能控制宿主机，可以按 NVIDIA 官方说明处理。新驱动可以用 NVIDIA capabilities 方式开放 profiler capability；旧方式是配置：

```text
options nvidia NVreg_RestrictProfilingToAdminUsers=0
```

放到 `/etc/modprobe.d/*.conf` 后重启，或重新加载 NVIDIA kernel module。重新加载 module 会影响正在使用 GPU 的进程，所以租来的机器上不要随便直接操作，优先问服务商或确认自己控制宿主机。

遇到这个错误时，ncu 输出里的 benchmark 时间不要用来判断 kernel 性能，因为 profiler 已经失败且运行环境带有额外开销。应该继续用：

```bash
KERNEL=shared_thread_tiled ./scripts/run_benchmark.sh
```

作为性能对比，直到 performance counters 权限打开后再看 ncu 指标。

## 为什么只 profile 一个 launch

benchmark 程序里会先跑 cuBLAS，再跑自定义 kernel。profile 脚本用：

```text
--kernel-name regex:shared_thread_tiled_kernel
--launch-count 1
--warmup 0
--iters 1
--no-verify
```

这样 Nsight Compute 只抓目标 custom kernel 的一次 launch，不把 cuBLAS、warmup、verify 混进来。

## 先看哪些指标

第一轮不用看太多，先回答几个问题。

## 1. SM 是否忙

看 `SpeedOfLight` 里的 SM 利用率。

如果 SM 利用率低，说明 kernel 没把计算单元喂饱。可能原因包括：

- occupancy 太低。
- warp stall 太多。
- global/shared memory load 跟不上。
- 每个线程工作量或 block shape 不合适。

如果 SM 利用率高，但性能仍然离 cuBLAS 很远，说明可能是指令效率、数据复用、warp-level tiling、Tensor Core 等更深层问题。

## 2. Memory 是否忙

看 `MemoryWorkloadAnalysis`。

重点看：

```text
DRAM throughput
L1/TEX throughput
L2 throughput
Global Load efficiency / sectors
Shared memory throughput
```

如果 DRAM throughput 很高，说明可能受 global memory 限制，下一步优先看 vectorized load、coalescing、减少 global load。

如果 shared memory throughput 或 shared load/store 指标很突出，说明瓶颈可能在 shared memory 访问模式。

## 3. Occupancy 是否太低

看 `Occupancy`。

重点看：

```text
Theoretical Occupancy
Achieved Occupancy
Registers Per Thread
Shared Memory Per Block
Block Limit Registers
Block Limit Shared Mem
Block Limit Warps
```

如果 registers per thread 太高，继续加大 thread tile 可能会更慢。

如果 shared memory per block 太高，继续增大 `Ktile` 或 output block 可能会降低驻留 block 数。

如果 achieved occupancy 明显低于 theoretical occupancy，通常要继续看 warp stall 原因。

## 4. Warp 在等什么

用 `PROFILE_LEVEL=detail` 后看 `WarpStateStats`。

常见方向：

- `Stall Long Scoreboard` 高：经常在等 global memory。
- `Stall Short Scoreboard` 高：经常在等 shared memory 或较短延迟依赖。
- `Stall Barrier` 高：`__syncthreads()` 开销明显，可能要看 K tile、double buffering。
- `Stall Not Selected` 高：warp 数可能足够，但调度竞争或指令结构还有问题。
- `Stall MIO Throttle` 高：memory instruction pipeline 压力大，可能 load/store 指令太多。

## 当前阶段怎么用

现在主要比较这几版：

```bash
KERNEL=shared_k_tiled ./scripts/profile_ncu.sh
KERNEL=shared_thread_tiled ./scripts/profile_ncu.sh
KERNEL=shared_thread_tiled_double_buffer ./scripts/profile_ncu.sh
KERNEL=shared_thread_tiled_cp_async ./scripts/profile_ncu.sh
```

如果 `shared_thread_tiled` 的 `Stall Long Scoreboard` 高，就继续优化 global load。

如果 `Stall Barrier` 高，就继续研究 `Ktile`、减少同步次数，或者后续做 double buffering。

如果 `Registers Per Thread` 已经明显偏高，就不要急着把每个线程的 tile 从 `2x2` 放大。

如果 global memory 指标已经不高，但 SM 利用率仍然不理想，下一步可能要进入 warp-level tiling 或更明确的 instruction scheduling。
