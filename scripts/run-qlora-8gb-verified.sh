#!/usr/bin/env bash
# Short live QLoRA SFT run on a local 8 GB NVIDIA GPU, then write a measured report.
#
# This script refuses to invent VRAM numbers. It requires nvidia-smi, a CUDA
# PyTorch build, and the optional [qlora] extra.
#
#   ./scripts/run-qlora-8gb-verified.sh
#   REPORT_PATH=docs/qlora-8gb-run-report.md MAX_STEPS=8 ./scripts/run-qlora-8gb-verified.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-${ROOT}/configs/qlora_8gb.yaml}"
DATASET="${DATASET:-${ROOT}/data/sft_sample.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/models/qlora-sft-verified}"
REPORT_PATH="${REPORT_PATH:-${ROOT}/docs/qlora-8gb-run-report.md}"
MAX_STEPS="${MAX_STEPS:-8}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required for a verified 8 GB QLoRA report" >&2
  exit 1
fi

if ! command -v llm-router-qlora >/dev/null 2>&1; then
  echo "llm-router-qlora not found. Install with: pip install -e \".[qlora]\"" >&2
  exit 1
fi

echo "GPU sample before training:"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv

llm-router-qlora \
  --config "${CONFIG}" \
  --stage sft \
  --dataset "${DATASET}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --record-report "${REPORT_PATH}"

echo "wrote verified report to ${REPORT_PATH}"
echo "sidecar JSON: ${REPORT_PATH%.md}.json"
