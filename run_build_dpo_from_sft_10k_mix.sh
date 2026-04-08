#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p logs data/reward tmp
LOG_FILE="${LOG_FILE:-logs/dpo_10k_mix_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "$LOG_FILE") 2>&1

INPUT_FILE="${INPUT_FILE:-data/finetune/train/sft_train_490K_rewrite_20K.jsonl}"
OUTPUT_FILE="${OUTPUT_FILE:-data/reward/dpo_from_sft_10k_mix.jsonl}"
TMP_DIR="${TMP_DIR:-tmp/dpo_10k_mix}"

SAMPLE_SIZE="${SAMPLE_SIZE:-10000}"
SAMPLE_MODE="${SAMPLE_MODE:-random}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"

TEACHER_COUNT="${TEACHER_COUNT:-5000}"
LOCAL_COUNT="${LOCAL_COUNT:-2500}"
CORRUPT_COUNT="${CORRUPT_COUNT:-2500}"

MODEL_NAME="${MODEL_NAME:-deepseek-chat}"
BASE_URL="${BASE_URL:-https://api.deepseek.com/v1}"
API_KEY="${API_KEY:-${DEEPSEEK_API_KEY:-${OPENAI_API_KEY:-}}}"

LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-model-base}"
LOCAL_TOKENIZER_PATH="${LOCAL_TOKENIZER_PATH:-$LOCAL_MODEL_PATH}"
LOCAL_MAX_NEW_TOKENS="${LOCAL_MAX_NEW_TOKENS:-256}"
LOCAL_TEMPERATURE="${LOCAL_TEMPERATURE:-0.8}"
NUM_CANDIDATES_TEACHER="${NUM_CANDIDATES_TEACHER:-3}"
NUM_CANDIDATES_LOCAL="${NUM_CANDIDATES_LOCAL:-1}"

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
echo "Split: teacher=$TEACHER_COUNT, local=$LOCAL_COUNT, corrupt=$CORRUPT_COUNT"
echo "Local model: $LOCAL_MODEL_PATH"

if [[ -z "$API_KEY" ]]; then
  echo "Teacher model split requires API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY."
  exit 1
fi

echo "Step 1/3: teacher-model rejected for first $TEACHER_COUNT samples"
python build_dpo_from_sft.py \
  --in_file "$INPUT_FILE" \
  --out_file "$TMP_DIR/teacher.jsonl" \
  --sample_size "$SAMPLE_SIZE" \
  --sample_mode "$SAMPLE_MODE" \
  --sample_seed "$SAMPLE_SEED" \
  --start 0 \
  --limit "$TEACHER_COUNT" \
  --rejected_mode model \
  --num_candidates "$NUM_CANDIDATES_TEACHER" \
  --model "$MODEL_NAME" \
  --base_url "$BASE_URL" \
  --api_key "$API_KEY"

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
  --local_temperature "$LOCAL_TEMPERATURE"

echo "Step 3/3: rule-based rejected for final $CORRUPT_COUNT samples"
python build_dpo_from_sft.py \
  --in_file "$INPUT_FILE" \
  --out_file "$TMP_DIR/corrupt.jsonl" \
  --sample_size "$SAMPLE_SIZE" \
  --sample_mode "$SAMPLE_MODE" \
  --sample_seed "$SAMPLE_SEED" \
  --start "$((TEACHER_COUNT + LOCAL_COUNT))" \
  --limit "$CORRUPT_COUNT" \
  --rejected_mode corrupt

cat "$TMP_DIR/teacher.jsonl" "$TMP_DIR/local.jsonl" "$TMP_DIR/corrupt.jsonl" > "$OUTPUT_FILE"

TEACHER_LINES=$(wc -l < "$TMP_DIR/teacher.jsonl" | tr -d ' ')
LOCAL_LINES=$(wc -l < "$TMP_DIR/local.jsonl" | tr -d ' ')
CORRUPT_LINES=$(wc -l < "$TMP_DIR/corrupt.jsonl" | tr -d ' ')
TOTAL_LINES=$(wc -l < "$OUTPUT_FILE" | tr -d ' ')

echo "Merged output: $OUTPUT_FILE"
echo "Counts: teacher=$TEACHER_LINES, local=$LOCAL_LINES, corrupt=$CORRUPT_LINES, total=$TOTAL_LINES"
