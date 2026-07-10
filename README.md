# CUDA GEMM Optimization Playground

## 项目结构

```text
.
├── benchmarks/
│   └── gemm_bench.cpp          # CUDA kernel 与 cuBLAS benchmark
├── include/gemm/
│   ├── common.cuh              # 公共类型、CUDA check、kernel 注册接口
│   ├── host_utils.hpp          # CPU reference、误差统计、GFLOPS 工具
│   └── kernels.cuh             # 自定义 kernel launcher 声明
├── scripts/
│   ├── run_benchmark.sh        # 一键构建并运行 benchmark
│   ├── run_correctness.sh      # 一键构建并运行正确性测试
│   ├── profile_ncu.sh          # Nsight Compute profiling 辅助脚本
│   └── triton_bench.py         # 可选 Triton benchmark 脚手架
├── src/
│   ├── gemm_registry.cpp       # 自定义 kernel 注册表
│   └── kernels/
│       ├── naive.cu            # 未优化 baseline
│       ├── thread_tiled.cu     # 多线程/每线程 tile 优化预留位置
│       └── shared_tiled.cu     # no-tile shared memory 学习版
└── tests/
    └── gemm_correctness.cpp    # 小尺寸正确性测试
```

## 计划实现的 kernel 阶段

1. `naive`: 每个 CUDA thread 计算一个 C 矩阵元素，作为正确性和 profiling baseline。
2. `thread_tiled_skeleton`: 后续用于实现每个 thread 计算多个元素、提升数据复用的版本。
3. `shared_tiled_skeleton`: shared memory 学习版。当前不做 K 维度 tile，只把每个 block 负责的 A 行和 B 列直接加载到 shared memory。
4. `shared_k_tiled`: 基础 K 维度 tiled shared memory 版本，每个 block 计算一个 `16x16` C 输出块。
5. `shared_thread_tiled`: 在 K-tiled shared memory 基础上，每个 block 覆盖 `32x32` 输出，每个 thread 计算 `2x2` 个 C 元素，当前实验使用 `Ktile=32`。
6. `shared_thread_tiled_double_buffer`: 同步 double-buffer 学习版，为后续 `cp.async` 做结构准备。
7. `shared_thread_tiled_cp_async`: 使用 `cp.async` 的 double-buffer 版本，尝试重叠 next tile 加载和 current tile 计算。
8. 可继续追加 `warp_tiled`、`tensor_core` 等版本，每完成一个阶段就在 benchmark 中留下可复现实验结果。

## 构建

需要 CUDA Toolkit、CMake 3.18+，并能链接 cuBLAS。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

如果 CMake 无法自动识别 GPU 架构，可以手动指定：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
```

当前租用服务器为 RTX 3090，建议使用：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
```

## 正确性测试

一键配置、编译并运行正确性测试：

```bash
./scripts/run_correctness.sh
```

也可以手动运行：

```bash
ctest --test-dir build --output-on-failure
```

也可以直接运行：

```bash
./build/gemm_correctness
```

测试会在小尺寸矩阵上用 CPU reference 检查所有已注册自定义 kernel。

## Benchmark

当前 benchmark 服务器环境记录在 [docs/benchmark_environment.md](docs/benchmark_environment.md)。

一键配置、编译并运行所有 custom kernel 和 cuBLAS 对比：

```bash
./scripts/run_benchmark.sh
```

默认参数是 `M=N=K=1024`、`warmup=5`、`iters=20`、`kernel=all`，结果会保存到 `results/`。

每次 benchmark 会生成带时间戳的两个文件，避免覆盖旧结果：

```text
results/YYYYMMDD_HHMMSS_<kernel>_m<M>_n<N>_k<K>_w<WARMUP>_i<ITERS>.csv
results/YYYYMMDD_HHMMSS_<kernel>_m<M>_n<N>_k<K>_w<WARMUP>_i<ITERS>.meta.txt
```

其中 `.csv` 是性能数据，`.meta.txt` 会记录 GPU 信息、矩阵规模、cuBLAS TF32 参数、运行命令和本次性能结果。

可以用环境变量改参数：

```bash
M=2048 N=2048 K=2048 ITERS=10 ./scripts/run_benchmark.sh
KERNEL=shared_tiled_skeleton ./scripts/run_benchmark.sh
KERNEL=shared_k_tiled ./scripts/run_benchmark.sh
KERNEL=shared_thread_tiled ./scripts/run_benchmark.sh
KERNEL=shared_thread_tiled_double_buffer ./scripts/run_benchmark.sh
KERNEL=shared_thread_tiled_cp_async ./scripts/run_benchmark.sh
```

注意：`shared_tiled_skeleton` 是为了学习 shared memory 的 no-tile 版本，会把每个 block 负责的 A 行和 B 列整段加载到 shared memory。它的 shared memory 用量随 K 增长，K 太大时可能会超过单个 block 的 shared memory 上限。真正高性能实现后续需要沿 K 维度做 tiling。

列出当前自定义 kernel：

```bash
./build/gemm_bench --list
```

运行默认 benchmark：

```bash
./build/gemm_bench --m 1024 --n 1024 --k 1024 --kernel all --warmup 5 --iters 20
```

输出是 CSV 格式，包含 backend、kernel、矩阵尺寸、平均耗时、GFLOPS 和误差：

```text
backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err
cublas,cublasSgemm,1024,1024,1024,...
custom,naive,1024,1024,1024,...
```

## Profiling

使用 Nsight Compute CLI 查看当前 kernel 瓶颈：

```bash
./scripts/profile_ncu.sh
PROFILE_LEVEL=detail ./scripts/profile_ncu.sh
```

默认 profile `shared_thread_tiled` 的一次 kernel launch，结果保存到 `results/profiles/`。更多指标说明见 [docs/profiling.md](docs/profiling.md)。

## Triton 对比

`scripts/triton_bench.py` 是可选脚手架，用于之后加入 Triton GEMM 实现或接入已有 Triton matmul。当前脚本只保留 benchmark 入口和输出格式，不包含高性能 Triton GEMM kernel。默认会跑 `torch.matmul` 作为 Python 侧参考；当你补好 Triton kernel 后，可以使用 `--backend triton`。

```bash
python scripts/triton_bench.py --m 1024 --n 1024 --k 1024
python scripts/triton_bench.py --backend triton --m 1024 --n 1024 --k 1024
```

## 后续记录建议

每实现一个 kernel 版本，建议记录：

- 使用的优化策略，比如 global memory coalescing、shared memory tiling、register tiling。
- benchmark 的 GPU 型号、CUDA 版本、矩阵尺寸、warmup/iters。
- 与上一个自定义版本、cuBLAS、Triton 的性能差距。
- Nsight Compute 中的关键指标，比如 occupancy、memory throughput、SM utilization。
