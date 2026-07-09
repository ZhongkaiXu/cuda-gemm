#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-"${ROOT_DIR}/build"}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCH="${CUDA_ARCH:-86}"
JOBS="${JOBS:-$(nproc)}"

KERNEL="${KERNEL:-naive}"
M="${M:-1024}"
N="${N:-1024}"
K="${K:-1024}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-20}"
RESULTS_DIR="${RESULTS_DIR:-"${ROOT_DIR}/results"}"

echo "[benchmark] configure: ${BUILD_TYPE}, sm_${CUDA_ARCH}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

echo "[benchmark] build target: gemm_bench"
cmake --build "${BUILD_DIR}" --target gemm_bench -j "${JOBS}"

mkdir -p "${RESULTS_DIR}"
OUT_FILE="${RESULTS_DIR}/${KERNEL}_m${M}_n${N}_k${K}_w${WARMUP}_i${ITERS}.csv"

echo "[benchmark] run ${KERNEL}: M=${M} N=${N} K=${K} warmup=${WARMUP} iters=${ITERS}"
echo "[benchmark] save: ${OUT_FILE}"
"${BUILD_DIR}/gemm_bench" \
  --m "${M}" \
  --n "${N}" \
  --k "${K}" \
  --kernel "${KERNEL}" \
  --warmup "${WARMUP}" \
  --iters "${ITERS}" | tee "${OUT_FILE}"

