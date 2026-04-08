#!/usr/bin/env bash
set -euo pipefail
[[ "${TRACE:-0}" == "1" ]] && set -x

# =============================================================
# Qwen3-4B local QLoRA SFT launcher (Linux bash)
# Usage:
#   ./run_sft_qwen3_4b_local.sh
# Env override:
#   PYTHON_CMD   Python entrypoint (default: stdbuf -oL -eL python -u)
#   CUDA_VISIBLE_DEVICES target GPU ids (default: 1)
#   LOG_FILE     optional path to also tee logs
#   FLASH_ATTN   True|False (default: True)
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
LOG_FILE="${LOG_FILE:-}"  # if set, logs will be tee'd
FLASH_ATTN="${FLASH_ATTN:-False}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# ----- Speed preset -----
if [[ "${FAST:-0}" == "1" ]]; then
  PER_TRAIN=8
  PER_EVAL=8
  ACCUM=2
  LOG_STEPS=50
  EVAL_STEPS=2000
  SAVE_STEPS=2000
  PREP_WORKERS=4
  DATALOADER_WORKERS=4
  AMP_FLAG="--bf16"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG=""
  SAVE_STRATEGY="steps"
else
  PER_TRAIN=4
  PER_EVAL=4
  ACCUM=1
  LOG_STEPS=50
  EVAL_STEPS=100
  SAVE_STEPS=100
  PREP_WORKERS=8
  DATALOADER_WORKERS=4
  AMP_FLAG="--bf16"
  TORCH_DTYPE="bfloat16"
  GRAD_CKPT_FLAG="--gradient_checkpointing True"
  SAVE_STRATEGY="steps"
fi

# ----- Paths -----
MODEL_PATH="./model-base"
TRAIN_SRC="./data/finetune/train/sft_train_10K.jsonl"
TRAIN_DIR="./data/finetune/train"
OUTPUT_DIR="outputs-sft-qwen3-4b-v1"
CACHE_DIR="./cache"

echo "[1/4] Checking required files..."
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${TRAIN_SRC}" ]]; then
  echo "[ERROR] Train file not found: ${TRAIN_SRC}" >&2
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
echo "[3/4] Starting SFT training..." "(logs: ${LOG_FILE:-stdout})"
echo "[3/4] Runtime opts: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, FLASH_ATTN=${FLASH_ATTN}, FAST=${FAST:-0}"

${PYTHON_CMD} supervised_finetuning.py \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file_dir "${TRAIN_DIR}" \
  --max_train_samples 10000 \
  --template_name qwen \
  --do_train \
  --do_eval \
  --use_peft True \
  --qlora True \
  --load_in_4bit True \
  --model_max_length 768 \
  --per_device_train_batch_size ${PER_TRAIN} \
  --per_device_eval_batch_size ${PER_EVAL} \
  --gradient_accumulation_steps ${ACCUM} \
  --num_train_epochs 2 \
  --learning_rate 2e-5 \
  --warmup_ratio 0.03 \
  --weight_decay 0.05 \
  --logging_strategy steps \
  --logging_steps ${LOG_STEPS} \
  --eval_strategy steps \
  --eval_steps ${EVAL_STEPS} \
  --save_strategy ${SAVE_STRATEGY} \
  --save_steps ${SAVE_STEPS} \
  --save_total_limit 2 \
  --preprocessing_num_workers ${PREP_WORKERS} \
  --dataloader_num_workers ${DATALOADER_WORKERS} \
  --target_modules all \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --torch_dtype ${TORCH_DTYPE} \
  ${AMP_FLAG} \
  ${GRAD_CKPT_FLAG} \
  --report_to tensorboard \
  --flash_attn ${FLASH_ATTN} \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}"

echo "[4/4] Done. Output: ${OUTPUT_DIR}"
