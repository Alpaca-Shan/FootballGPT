#!/usr/bin/env bash
set -euo pipefail
[[ "${TRACE:-0}" == "1" ]] && set -x

# =============================================================
# Qwen3-4B local QLoRA Reward Model launcher (Linux bash)
# Usage:
#   ./run_rm_qwen3_4b.sh
# Env override:
#   PYTHON_CMD   Python entrypoint (default: stdbuf -oL -eL python -u)
#   CUDA_VISIBLE_DEVICES target GPU ids (default: 1)
#   LOG_FILE     optional path to also tee logs
#   REPORT_TO    logger backends, e.g. tensorboard (default: tensorboard)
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
REPORT_TO="${REPORT_TO:-None}"

# ----- Speed preset -----
if [[ "${FAST:-0}" == "1" ]]; then
  PER_TRAIN=4
  PER_EVAL=4
  ACCUM=1
  LOG_STEPS=20
  EVAL_STEPS=100
  SAVE_STEPS=100
  PREP_WORKERS=4
  AMP_FLAG="--bf16"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG=""
  MAX_TRAIN_SAMPLES=10000
  MAX_EVAL_SAMPLES=200
  EPOCHS=1
else
  PER_TRAIN=4
  PER_EVAL=4
  ACCUM=1
  LOG_STEPS=10
  EVAL_STEPS=50
  SAVE_STEPS=50
  PREP_WORKERS=4
  AMP_FLAG="--bf16"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG="--gradient_checkpointing True"
  MAX_TRAIN_SAMPLES=10000
  MAX_EVAL_SAMPLES=600
  EPOCHS=1
fi

# ----- Paths -----
MODEL_PATH="${MODEL_PATH:-./merged_sft}"
TRAIN_SRC="${TRAIN_SRC:-./data/reward/train/dpo_train_5K.jsonl}"
TRAIN_DIR="${TRAIN_DIR:-./data/reward/train}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs-rm-qwen3-4b-v1}"
CACHE_DIR="${CACHE_DIR:-./cache}"

# RM script always splits eval from train_file_dir; this controls split ratio.
VAL_SPLIT_PERCENT="${VAL_SPLIT_PERCENT:-10}"

echo "[1/4] Checking required files..."
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${TRAIN_SRC}" ]]; then
  echo "[ERROR] Reward train file not found: ${TRAIN_SRC}" >&2
  echo "[HINT] Prepare DPO-style pairs with fields: system/history/question/response_chosen/response_rejected" >&2
  exit 1
fi

echo "[2/4] Preparing reward-train directory..."
mkdir -p "${TRAIN_DIR}"
if [[ "${TRAIN_SRC}" != "${TRAIN_DIR}/$(basename "${TRAIN_SRC}")" ]]; then
  cp -f "${TRAIN_SRC}" "${TRAIN_DIR}/"
fi

if [[ -n "${LOG_FILE}" ]]; then
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

echo "[3/4] Starting Reward Model training..." "(logs: ${LOG_FILE:-stdout})"
echo "[3/4] Runtime opts: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, FAST=${FAST:-0}, REPORT_TO=${REPORT_TO}"

${PYTHON_CMD} reward_modeling.py \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file_dir "${TRAIN_DIR}" \
  --do_train \
  --do_eval \
  --use_peft True \
  --seed 42 \
  --validation_split_percentage "${VAL_SPLIT_PERCENT}" \
  --max_train_samples "${MAX_TRAIN_SAMPLES}" \
  --max_eval_samples "${MAX_EVAL_SAMPLES}" \
  --per_device_train_batch_size "${PER_TRAIN}" \
  --per_device_eval_batch_size "${PER_EVAL}" \
  --gradient_accumulation_steps "${ACCUM}" \
  --num_train_epochs "${EPOCHS}" \
  --learning_rate 2e-5 \
  --warmup_ratio 0.03 \
  --weight_decay 0.001 \
  --logging_strategy steps \
  --logging_steps "${LOG_STEPS}" \
  --eval_strategy steps \
  --eval_steps "${EVAL_STEPS}" \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 2 \
  --max_source_length 1024 \
  --max_target_length 1024 \
  --preprocessing_num_workers "${PREP_WORKERS}" \
  --target_modules all \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --torch_dtype "${TORCH_DTYPE}" \
  ${AMP_FLAG} \
  ${GRAD_CKPT_FLAG} \
  --report_to "${REPORT_TO}" \
  --remove_unused_columns False \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}"

echo "[4/4] Done. Output: ${OUTPUT_DIR}"
