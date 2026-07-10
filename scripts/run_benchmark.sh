#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-"${ROOT_DIR}/build"}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCH="${CUDA_ARCH:-86}"
JOBS="${JOBS:-$(nproc)}"

KERNEL="${KERNEL:-all}"
M="${M:-1024}"
N="${N:-1024}"
K="${K:-1024}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-20}"
RESULTS_DIR="${RESULTS_DIR:-"${ROOT_DIR}/results"}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
SAFE_KERNEL="${KERNEL//[^A-Za-z0-9_.-]/_}"

echo "[benchmark] configure: ${BUILD_TYPE}, sm_${CUDA_ARCH}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

echo "[benchmark] build target: gemm_bench"
cmake --build "${BUILD_DIR}" --target gemm_bench -j "${JOBS}"

mkdir -p "${RESULTS_DIR}"
OUT_BASENAME="${TIMESTAMP}_${SAFE_KERNEL}_m${M}_n${N}_k${K}_w${WARMUP}_i${ITERS}"
OUT_FILE="${RESULTS_DIR}/${OUT_BASENAME}.csv"
META_FILE="${RESULTS_DIR}/${OUT_BASENAME}.meta.txt"

{
  echo "timestamp=${TIMESTAMP}"
  echo "root_dir=${ROOT_DIR}"
  echo "build_dir=${BUILD_DIR}"
  echo "build_type=${BUILD_TYPE}"
  echo "cuda_arch=sm_${CUDA_ARCH}"
  echo "kernel=${KERNEL}"
  echo "problem_m=${M}"
  echo "problem_n=${N}"
  echo "problem_k=${K}"
  echo "warmup=${WARMUP}"
  echo "iters=${ITERS}"
  echo "gemm_alpha=1.0"
  echo "gemm_beta=0.0"
  if command -v git >/dev/null 2>&1 && git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "git_head=$(git -C "${ROOT_DIR}" rev-parse --short HEAD)"
    echo "git_dirty=$(git -C "${ROOT_DIR}" status --short | wc -l | tr -d ' ')"
  else
    echo "git_head=unavailable"
    echo "git_dirty=unavailable"
  fi
  echo
  echo "[cuBLAS]"
  echo "api=cublasSgemm"
  echo "math_mode=CUBLAS_TF32_TENSOR_OP_MATH"
  echo "storage=row-major input matrices"
  echo "cuBLAS_interpretation=C^T = B^T * A^T"
  echo "op_a=CUBLAS_OP_N"
  echo "op_b=CUBLAS_OP_N"
  echo "m_arg=N=${N}"
  echo "n_arg=M=${M}"
  echo "k_arg=K=${K}"
  echo "lda_for_B=N=${N}"
  echo "ldb_for_A=K=${K}"
  echo "ldc_for_C=N=${N}"
  echo
  echo "[GPU]"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L || echo "nvidia-smi -L failed"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader || echo "nvidia-smi query failed"
  else
    echo "nvidia-smi=unavailable"
  fi
  echo
  echo "[CUDA]"
  if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
  else
    echo "nvcc=unavailable"
  fi
  echo
  echo "[Command]"
  echo "KERNEL=${KERNEL} M=${M} N=${N} K=${K} WARMUP=${WARMUP} ITERS=${ITERS} CUDA_ARCH=${CUDA_ARCH} ${ROOT_DIR}/scripts/run_benchmark.sh"
} > "${META_FILE}"

echo "[benchmark] run ${KERNEL}: M=${M} N=${N} K=${K} warmup=${WARMUP} iters=${ITERS}"
echo "[benchmark] save: ${OUT_FILE}"
echo "[benchmark] metadata: ${META_FILE}"
"${BUILD_DIR}/gemm_bench" \
  --m "${M}" \
  --n "${N}" \
  --k "${K}" \
  --kernel "${KERNEL}" \
  --warmup "${WARMUP}" \
  --iters "${ITERS}" | tee "${OUT_FILE}"

{
  echo
  echo "[Performance]"
  cat "${OUT_FILE}"
} >> "${META_FILE}"
