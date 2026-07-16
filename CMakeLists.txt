cmake_minimum_required(VERSION 3.18)

project(cuda_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(gemm_kernels STATIC
  src/kernels/naive.cu
  src/kernels/thread_tiled.cu
  src/kernels/shared_tiled.cu
  src/kernels/wmma_tf32.cu
  src/kernels/mma_sync_tf32.cu
  src/kernels/mma_sync_tf32_pipeline.cu
  src/gemm_registry.cpp
)

target_include_directories(gemm_kernels
  PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(gemm_kernels
  PUBLIC
    CUDA::cudart
)

target_compile_options(gemm_kernels
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

add_executable(gemm_bench
  benchmarks/gemm_bench.cpp
)

target_link_libraries(gemm_bench
  PRIVATE
    gemm_kernels
    CUDA::cublas
)

add_executable(gemm_correctness
  tests/gemm_correctness.cpp
)

target_link_libraries(gemm_correctness
  PRIVATE
    gemm_kernels
    CUDA::cublas
)

enable_testing()
add_test(NAME gemm_correctness COMMAND gemm_correctness)
