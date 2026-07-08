# Benchmark Environment

## GPU

| Item                                    | Value                   |
| --------------------------------------- | ----------------------- |
| GPU                                     | NVIDIA GeForce RTX 3090 |
| GPU memory                              | 24576 MiB               |
| CUDA architecture                       | `sm_86`               |
| Driver version                          | 535.183.06              |
| CUDA runtime version from`nvidia-smi` | 12.4                    |
| Persistence mode                        | On                      |
| Power limit                             | 350 W                   |
| MIG mode                                | N/A                     |

构建时建议显式指定：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
```

## CUDA Toolkit

| Item             | Value                               |
| ---------------- | ----------------------------------- |
| CUDA Toolkit     | 12.4                                |
| `nvcc` version | V12.4.131                           |
| Build            | cuda_12.4.r12.4/compiler.34097967_0 |

## Build Tools

| Tool  | Version |
| ----- | ------- |
| CMake | 3.22.1  |

## CPU

| Item             | Value                           |
| ---------------- | ------------------------------- |
| CPU              | AMD EPYC 7601 32-Core Processor |
| Architecture     | x86_64                          |
| Sockets          | 1                               |
| Cores per socket | 32                              |
| Threads per core | 2                               |
| Logical CPUs     | 64                              |
| Max frequency    | 2200 MHz                        |
| NUMA nodes       | 4                               |
| L3 cache         | 64 MiB                          |

## OS

| Item          | Value                    |
| ------------- | ------------------------ |
| Kernel        | Linux 5.15.0-124-generic |
| Distro family | Ubuntu kernel            |
| Machine       | x86_64                   |
