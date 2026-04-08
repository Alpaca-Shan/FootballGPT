#!/usr/bin/env bash
set -euo pipefail
[[ "${TRACE:-0}" == "1" ]] && set -x

# =============================================================
# Qwen3-4B local QLoRA DPO launcher (Linux bash)
# Usage:
#   ./run_dpo_qwen_4b.sh
# Env override:
#   PYTHON_CMD   Python entrypoint (default: stdbuf -oL -eL python -u)
#   CUDA_VISIBLE_DEVICES target GPU ids (default: 1)
#   LOG_FILE     optional path to also tee logs
#   REPORT_TO    logger backends, e.g. swanlab or tensorboard,swanlab (default: swanlab)
#   SWANLAB_PROJECT         SwanLab project name (default: MedicalGPT-DPO)
#   SWANLAB_EXPERIMENT_NAME SwanLab experiment name (default: qwen3-4b-dpo-v1)
#   SWANLAB_WORKSPACE       SwanLab workspace/team (default: empty)
#   SWANLAB_MODE            SwanLab mode, cloud or local (default: cloud)
#   TRACE=1      enable bash x debug
#   FAST=1       use faster settings (larger batch, fewer eval/save, no grad ckpt, bf16)
# =============================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ----- Runtime safety flags -----
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# ----- Python command (edit or override PYTHON_CMD) -----
if command -v stdbuf >/dev/null 2>&1; then
  PYTHON_CMD_DEFAULT="stdbuf -oL -eL python -u"
else
  PYTHON_CMD_DEFAULT="python -u"
fi
PYTHON_CMD="${PYTHON_CMD:-${PYTHON_CMD_DEFAULT}}"
LOG_FILE="${LOG_FILE:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
REPORT_TO="${REPORT_TO:-swanlab}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-MedicalGPT-DPO}"
SWANLAB_EXPERIMENT_NAME="${SWANLAB_EXPERIMENT_NAME:-qwen3-4b-dpo-v1}"
SWANLAB_WORKSPACE="${SWANLAB_WORKSPACE:-}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

# ----- Speed preset -----
if [[ "${FAST:-0}" == "1" ]]; then
  PER_TRAIN=4
  PER_EVAL=2
  ACCUM=2
  LOG_STEPS=20
  EVAL_STEPS=100
  SAVE_STEPS=100
  PREP_WORKERS=4
  AMP_FLAG="--bf16 True --fp16 False"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG=""
  MAX_STEPS=300
else
  PER_TRAIN=4
  PER_EVAL=4
  ACCUM=1
  LOG_STEPS=20
  EVAL_STEPS=100
  SAVE_STEPS=100
  PREP_WORKERS=4
  AMP_FLAG="--bf16 True --fp16 False"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG="--gradient_checkpointing True"
  MAX_STEPS=300
fi

# ----- Paths -----
MODEL_PATH="./merged_sft"
TRAIN_SRC="./data/reward/train/dpo_train_5K.jsonl"
TRAIN_DIR="./data/reward/train"
OUTPUT_DIR="outputs-dpo-qwen3-4b-v1"
CACHE_DIR="./cache"

echo "[1/4] Checking required files..."
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${TRAIN_SRC}" ]]; then
  echo "[ERROR] Train file not found: ${TRAIN_SRC}" >&2
  echo "[HINT] Use split_eval_subset.py to build DPO train split files first." >&2
  exit 1
fi

echo "[2/4] Preparing train directory..."
mkdir -p "${TRAIN_DIR}"
# Skip copy when source already in place
if [[ "${TRAIN_SRC}" != "${TRAIN_DIR}/$(basename "${TRAIN_SRC}")" ]]; then
  cp -f "${TRAIN_SRC}" "${TRAIN_DIR}/"
fi

if [[ -n "${LOG_FILE}" ]]; then
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi
echo "[3/4] Starting DPO training..." "(logs: ${LOG_FILE:-stdout})"
echo "[3/4] Runtime opts: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, FAST=${FAST:-0}, REPORT_TO=${REPORT_TO}"

${PYTHON_CMD} dpo_training.py \
  --model_name_or_path "${MODEL_PATH}" \
  --template_name qwen \
  --train_file_dir "${TRAIN_DIR}" \
  --do_train \
  --do_eval \
  --use_peft True \
  --qlora True \
  --load_in_4bit True \
  --per_device_train_batch_size ${PER_TRAIN} \
  --per_device_eval_batch_size ${PER_EVAL} \
  --gradient_accumulation_steps ${ACCUM} \
  --max_train_samples 10000 \
  --max_eval_samples 100 \
  --max_steps ${MAX_STEPS} \
  --logging_steps ${LOG_STEPS} \
  --eval_steps ${EVAL_STEPS} \
  --save_steps ${SAVE_STEPS} \
  --max_source_length 1024 \
  --max_target_length 1024 \
  --target_modules all \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --torch_dtype ${TORCH_DTYPE} \
  ${AMP_FLAG} \
  ${GRAD_CKPT_FLAG} \
  --report_to "${REPORT_TO}" \
  --swanlab_project "${SWANLAB_PROJECT}" \
  --swanlab_experiment_name "${SWANLAB_EXPERIMENT_NAME}" \
  --swanlab_workspace "${SWANLAB_WORKSPACE}" \
  --swanlab_mode "${SWANLAB_MODE}" \
  --remove_unused_columns False \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}"

echo "[4/4] Done. Output: ${OUTPUT_DIR}"
