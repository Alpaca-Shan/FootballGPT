#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p logs data/reward tmp
LOG_FILE="${LOG_FILE:-logs/dpo_5k_mix_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "$LOG_FILE") 2>&1

INPUT_FILE="${INPUT_FILE:-data/finetune/train/sft_train_10K.jsonl}"
OUTPUT_FILE="${OUTPUT_FILE:-data/reward/dpo_5K_mix.jsonl}"
TMP_DIR="${TMP_DIR:-tmp/dpo_5k_mix}"

SAMPLE_SIZE="${SAMPLE_SIZE:-6000}"
SAMPLE_MODE="${SAMPLE_MODE:-random}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"

TEACHER_COUNT="${TEACHER_COUNT:-4000}"
LOCAL_COUNT="${LOCAL_COUNT:-1500}"
CORRUPT_COUNT="${CORRUPT_COUNT:-500}"

MODEL_NAME="${MODEL_NAME:-deepseek-chat}"
BASE_URL="${BASE_URL:-https://api.deepseek.com/v1}"
API_KEY="${DEEPSEEK_API_KEY:-${API_KEY:-${OPENAI_API_KEY:-}}}"

LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-model-base}"
LOCAL_TOKENIZER_PATH="${LOCAL_TOKENIZER_PATH:-$LOCAL_MODEL_PATH}"
LOCAL_MAX_NEW_TOKENS="${LOCAL_MAX_NEW_TOKENS:-256}"
LOCAL_TEMPERATURE="${LOCAL_TEMPERATURE:-0.8}"
NUM_CANDIDATES_TEACHER="${NUM_CANDIDATES_TEACHER:-2}"
NUM_CANDIDATES_LOCAL="${NUM_CANDIDATES_LOCAL:-1}"
RELAX_FILTER="${RELAX_FILTER:-0}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
LOCAL_BATCH_SIZE="${LOCAL_BATCH_SIZE:-4}"

if [[ "$RELAX_FILTER" == "1" ]]; then
  TEACHER_MIN_SIMILARITY="${TEACHER_MIN_SIMILARITY:-0.20}"
  TEACHER_MAX_SIMILARITY="${TEACHER_MAX_SIMILARITY:-1.00}"
  TEACHER_MIN_LEN_RATIO="${TEACHER_MIN_LEN_RATIO:-0.60}"
  MIN_SIMILARITY="${MIN_SIMILARITY:-0.00}"
  MAX_SIMILARITY="${MAX_SIMILARITY:-1.00}"
  MIN_LEN_RATIO="${MIN_LEN_RATIO:-0.10}"
else
  TEACHER_MIN_SIMILARITY="${TEACHER_MIN_SIMILARITY:-0.45}"
  TEACHER_MAX_SIMILARITY="${TEACHER_MAX_SIMILARITY:-0.98}"
  TEACHER_MIN_LEN_RATIO="${TEACHER_MIN_LEN_RATIO:-0.85}"
  MIN_SIMILARITY="${MIN_SIMILARITY:-0.25}"
  MAX_SIMILARITY="${MAX_SIMILARITY:-0.92}"
  MIN_LEN_RATIO="${MIN_LEN_RATIO:-0.35}"
fi

mkdir -p "$TMP_DIR"
rm -f "$TMP_DIR"/*.jsonl

TOTAL=$((TEACHER_COUNT + LOCAL_COUNT + CORRUPT_COUNT))
if [[ "$TOTAL" -ne "$SAMPLE_SIZE" ]]; then
  echo "TEACHER_COUNT + LOCAL_COUNT + CORRUPT_COUNT must equal SAMPLE_SIZE."
  echo "Current total=$TOTAL, SAMPLE_SIZE=$SAMPLE_SIZE"
  exit 1
fi

echo "Log file: $LOG_FILE"
echo "Input file: $INPUT_FILE"
echo "Output file: $OUTPUT_FILE"
echo "Sample size: $SAMPLE_SIZE"
echo "Split: teacher_chosen=$TEACHER_COUNT, local_rejected=$LOCAL_COUNT, corrupt_rejected=$CORRUPT_COUNT"
echo "Local model: $LOCAL_MODEL_PATH"
echo "Relax filter: $RELAX_FILTER"
echo "Parallel workers: $PARALLEL_WORKERS"
echo "Local batch size: $LOCAL_BATCH_SIZE"

if [[ "$TEACHER_COUNT" -gt 0 && -z "$API_KEY" ]]; then
  echo "Teacher-chosen split requires API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY."
  exit 1
fi

PARTS=()

if [[ "$TEACHER_COUNT" -gt 0 ]]; then
  echo "Step 1/3: teacher-rewritten chosen for first $TEACHER_COUNT samples"
  python build_dpo_from_sft.py \
    --in_file "$INPUT_FILE" \
    --out_file "$TMP_DIR/teacher_chosen.jsonl" \
    --sample_size "$SAMPLE_SIZE" \
    --sample_mode "$SAMPLE_MODE" \
    --sample_seed "$SAMPLE_SEED" \
    --start 0 \
    --limit "$TEACHER_COUNT" \
    --pair_mode teacher_chosen \
    --num_candidates "$NUM_CANDIDATES_TEACHER" \
    --model "$MODEL_NAME" \
    --base_url "$BASE_URL" \
    --api_key "$API_KEY" \
    --parallel_workers "$PARALLEL_WORKERS" \
    --teacher_min_similarity "$TEACHER_MIN_SIMILARITY" \
    --teacher_max_similarity "$TEACHER_MAX_SIMILARITY" \
    --teacher_min_len_ratio "$TEACHER_MIN_LEN_RATIO"
  PARTS+=("$TMP_DIR/teacher_chosen.jsonl")
fi

if [[ "$LOCAL_COUNT" -gt 0 ]]; then
  echo "Step 2/3: local-model rejected for next $LOCAL_COUNT samples"
  python build_dpo_from_sft.py \
    --in_file "$INPUT_FILE" \
    --out_file "$TMP_DIR/local.jsonl" \
    --sample_size "$SAMPLE_SIZE" \
    --sample_mode "$SAMPLE_MODE" \
    --sample_seed "$SAMPLE_SEED" \
    --start "$TEACHER_COUNT" \
    --limit "$LOCAL_COUNT" \
    --rejected_mode local_model \
    --num_candidates "$NUM_CANDIDATES_LOCAL" \
    --local_model_path "$LOCAL_MODEL_PATH" \
    --local_tokenizer_path "$LOCAL_TOKENIZER_PATH" \
    --local_max_new_tokens "$LOCAL_MAX_NEW_TOKENS" \
    --local_temperature "$LOCAL_TEMPERATURE" \
    --local_batch_size "$LOCAL_BATCH_SIZE" \
    --min_similarity "$MIN_SIMILARITY" \
    --max_similarity "$MAX_SIMILARITY" \
    --min_len_ratio "$MIN_LEN_RATIO"
  PARTS+=("$TMP_DIR/local.jsonl")
fi

if [[ "$CORRUPT_COUNT" -gt 0 ]]; then
  echo "Step 3/3: safe rule-based noisy rejected for final $CORRUPT_COUNT samples"
  python build_dpo_from_sft.py \
    --in_file "$INPUT_FILE" \
    --out_file "$TMP_DIR/corrupt.jsonl" \
    --sample_size "$SAMPLE_SIZE" \
    --sample_mode "$SAMPLE_MODE" \
    --sample_seed "$SAMPLE_SEED" \
    --start "$((TEACHER_COUNT + LOCAL_COUNT))" \
    --limit "$CORRUPT_COUNT" \
    --rejected_mode corrupt \
    --min_similarity "$MIN_SIMILARITY" \
    --max_similarity "$MAX_SIMILARITY" \
    --min_len_ratio "$MIN_LEN_RATIO"
  PARTS+=("$TMP_DIR/corrupt.jsonl")
fi

if [[ "${#PARTS[@]}" -eq 0 ]]; then
  echo "No steps requested. Set at least one of TEACHER_COUNT, LOCAL_COUNT, or CORRUPT_COUNT above zero."
  exit 1
fi

cat "${PARTS[@]}" > "$OUTPUT_FILE"

TEACHER_LINES=0
LOCAL_LINES=0
CORRUPT_LINES=0
if [[ -f "$TMP_DIR/teacher_chosen.jsonl" ]]; then TEACHER_LINES=$(wc -l < "$TMP_DIR/teacher_chosen.jsonl" | tr -d ' '); fi
if [[ -f "$TMP_DIR/local.jsonl" ]]; then LOCAL_LINES=$(wc -l < "$TMP_DIR/local.jsonl" | tr -d ' '); fi
if [[ -f "$TMP_DIR/corrupt.jsonl" ]]; then CORRUPT_LINES=$(wc -l < "$TMP_DIR/corrupt.jsonl" | tr -d ' '); fi
TOTAL_LINES=$(wc -l < "$OUTPUT_FILE" | tr -d ' ')

echo "Merged output: $OUTPUT_FILE"
echo "Counts: teacher_chosen=$TEACHER_LINES, local=$LOCAL_LINES, corrupt=$CORRUPT_LINES, total=$TOTAL_LINES"
