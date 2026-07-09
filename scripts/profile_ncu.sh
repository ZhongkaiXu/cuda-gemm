#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-"${ROOT_DIR}/build"}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCH="${CUDA_ARCH:-86}"
JOBS="${JOBS:-$(nproc)}"

KERNEL="${KERNEL:-shared_thread_tiled}"
KERNEL_REGEX="${KERNEL_REGEX:-shared_thread_tiled_kernel}"
M="${M:-1024}"
N="${N:-1024}"
K="${K:-1024}"
PROFILE_LEVEL="${PROFILE_LEVEL:-quick}"
RESULTS_DIR="${RESULTS_DIR:-"${ROOT_DIR}/results/profiles"}"

if ! command -v ncu >/dev/null 2>&1; then
  echo "[profile] ncu not found. Install Nsight Compute CLI or add it to PATH." >&2
  exit 1
fi

echo "[profile] configure: ${BUILD_TYPE}, sm_${CUDA_ARCH}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

echo "[profile] build target: gemm_bench"
cmake --build "${BUILD_DIR}" --target gemm_bench -j "${JOBS}"

mkdir -p "${RESULTS_DIR}"
OUT_FILE="${RESULTS_DIR}/${KERNEL}_m${M}_n${N}_k${K}_${PROFILE_LEVEL}"

NCU_SECTIONS=(
  --section LaunchStats
  --section Occupancy
  --section SpeedOfLight
  --section MemoryWorkloadAnalysis
)

if [[ "${PROFILE_LEVEL}" == "detail" ]]; then
  NCU_SECTIONS+=(
    --section ComputeWorkloadAnalysis
    --section SchedulerStats
    --section WarpStateStats
  )
elif [[ "${PROFILE_LEVEL}" != "quick" ]]; then
  echo "[profile] PROFILE_LEVEL must be quick or detail, got: ${PROFILE_LEVEL}" >&2
  exit 1
fi

echo "[profile] kernel=${KERNEL}, ncu regex=${KERNEL_REGEX}"
echo "[profile] problem: M=${M} N=${N} K=${K}"
echo "[profile] export: ${OUT_FILE}.ncu-rep"

ncu \
  --force-overwrite \
  --target-processes all \
  --kernel-name "regex:${KERNEL_REGEX}" \
  --launch-count 1 \
  --export "${OUT_FILE}" \
  "${NCU_SECTIONS[@]}" \
  "${BUILD_DIR}/gemm_bench" \
    --m "${M}" \
    --n "${N}" \
    --k "${K}" \
    --kernel "${KERNEL}" \
    --warmup 0 \
    --iters 1 \
    --no-verify

