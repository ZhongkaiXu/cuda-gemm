#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-"${ROOT_DIR}/build"}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCH="${CUDA_ARCH:-86}"
JOBS="${JOBS:-$(nproc)}"

echo "[correctness] configure: ${BUILD_TYPE}, sm_${CUDA_ARCH}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

echo "[correctness] build target: gemm_correctness"
cmake --build "${BUILD_DIR}" --target gemm_correctness -j "${JOBS}"

echo "[correctness] run tests"
ctest --test-dir "${BUILD_DIR}" --output-on-failure -R gemm_correctness

