#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

RUN_NAME="${1:-synthetic_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
RUN_DIR="outputs/${RUN_NAME}"

if [[ -e "${RUN_DIR}" ]]; then
  echo "Run directory already exists: ${RUN_DIR}" >&2
  exit 2
fi

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

echo "[1/2] Generate utility landscapes"
if [[ ! -f data/truth.json ]]; then
  "${PYTHON_BIN}" scripts/generate_data.py --out-dir data --jobs 8
fi

echo "[2/2] Run surrogate and selection experiments"
"${PYTHON_BIN}" scripts/run_experiments.py \
  --truth-path data/truth.json --dataset-name synthetic \
  --out-dir "${RUN_DIR}" --device "${DEVICE}"

ln -sfn "${RUN_NAME}" outputs/latest
echo "Experiment complete: ${RUN_DIR}"
