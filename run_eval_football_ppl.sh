#!/usr/bin/env bash
set -euo pipefail

# Evaluate local model perplexity on eval_tasks/football_sft_ppl.yaml via lm-evaluation-harness.
# Usage:
#   bash run_eval_football_ppl.sh
#   MODEL_PATH=./model-base DEVICE=cuda:0 BATCH_SIZE=auto bash run_eval_football_ppl.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
HARNESS_ROOT="${PROJECT_ROOT}/lm-evaluation-harness"

MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model-base}"
TASK_NAME="${TASK_NAME:-football_sft_ppl}"
TASK_DIR="${TASK_DIR:-${PROJECT_ROOT}/eval_tasks}"
TASK_YAML="${TASK_YAML:-${TASK_DIR}/football_sft_ppl.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/eval_results/football_dpo_ppl}"
OUTPUT_JSON="${OUTPUT_JSON:-${OUTPUT_DIR}/model_dpo_ppl.json}"

DEVICE="${DEVICE:-cuda:1}"
BATCH_SIZE="${BATCH_SIZE:-auto}"
DTYPE="${DTYPE:-float16}"
LIMIT="${LIMIT:-}"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${HARNESS_ROOT}:${PYTHONPATH:-}"

if [[ ! -d "${HARNESS_ROOT}" ]]; then
  echo "[ERROR] lm-evaluation-harness not found: ${HARNESS_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] model path seems invalid (missing config.json): ${MODEL_PATH}" >&2
  exit 1
fi

if [[ ! -f "${TASK_YAML}" ]]; then
  echo "[ERROR] task yaml not found: ${TASK_YAML}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

echo "[INFO] Evaluating task=${TASK_NAME} model=${MODEL_PATH}"
echo "[INFO] output=${OUTPUT_JSON}"

CMD=(
  python -m lm_eval run
  --model hf
  --model_args "pretrained=${MODEL_PATH},tokenizer=${MODEL_PATH},dtype=${DTYPE},trust_remote_code=True"
  --tasks "${TASK_NAME}"
  --include_path "${TASK_DIR}"
  --batch_size "${BATCH_SIZE}"
  --device "${DEVICE}"
  --output_path "${OUTPUT_JSON}"
)

if [[ -n "${LIMIT}" ]]; then
  CMD+=(--limit "${LIMIT}")
fi

"${CMD[@]}"

RESULT_JSON="${OUTPUT_JSON}"
if [[ ! -f "${RESULT_JSON}" ]]; then
  LATEST_JSON="$(ls -1t "${OUTPUT_DIR}"/*.json 2>/dev/null | head -n 1 || true)"
  if [[ -z "${LATEST_JSON}" ]]; then
    echo "[ERROR] Evaluation finished but no result json found under: ${OUTPUT_DIR}" >&2
    exit 1
  fi
  RESULT_JSON="${LATEST_JSON}"
  echo "[WARN] Requested output file not found, using latest result: ${RESULT_JSON}"
fi

echo "[INFO] Evaluation finished. Extracting quantitative metrics..."
python - <<'PY' "${RESULT_JSON}" "${TASK_NAME}"
import json
import math
import sys

output_json = sys.argv[1]
task_name = sys.argv[2]

with open(output_json, "r", encoding="utf-8") as f:
    result = json.load(f)

task_res = result.get("results", {}).get(task_name, {})
if not task_res:
    print(f"[WARN] No task result found for: {task_name}")
    print("[HINT] Check task name and output json structure.")
    sys.exit(0)

numeric_metrics = []
for k, v in task_res.items():
    if not isinstance(v, (int, float)):
        continue
    if k == "sample_len":
        continue
    if "_stderr" in k:
        continue
    numeric_metrics.append((k, v))

if not numeric_metrics:
    print(f"[WARN] No numeric metric found in task result keys: {list(task_res.keys())}")
    sys.exit(0)

def stderr_key_for(metric_key: str) -> str:
    if metric_key.endswith(",none"):
        return metric_key.replace(",none", "_stderr,none")
    return f"{metric_key}_stderr"

print(f"[RESULT] task={task_name} sample_len={task_res.get('sample_len', 'N/A')}")
for metric_name, metric_val in sorted(numeric_metrics, key=lambda x: x[0]):
    stderr_key = stderr_key_for(metric_name)
    stderr_val = task_res.get(stderr_key)
    if isinstance(stderr_val, (int, float)):
        print(f"[RESULT] {task_name} {metric_name} = {metric_val} (stderr={stderr_val})")
    else:
        print(f"[RESULT] {task_name} {metric_name} = {metric_val}")

# Derive non-normalized conditional perplexity from mean loglikelihood
# to avoid lm-eval bootstrap overflow on extremely large exp() values.
raw_ll_key = None
raw_ll_value = None
for key in (
    "raw_loglikelihood,none",
    "avg_loglikelihood,none",  # backward compatibility with older outputs
    "raw_loglikelihood",
    "avg_loglikelihood",
):
    val = task_res.get(key)
    if isinstance(val, (int, float)):
        raw_ll_key = key
        raw_ll_value = val
        break

if isinstance(raw_ll_value, (int, float)):
    log_ppl_raw = -raw_ll_value
    if log_ppl_raw > 700:
        print(
            f"[RESULT] {task_name} perplexity_raw_derived = inf "
            f"(log_ppl={log_ppl_raw}, from={raw_ll_key})"
        )
    else:
        ppl_raw = math.exp(log_ppl_raw)
        print(
            f"[RESULT] {task_name} perplexity_raw_derived = {ppl_raw} "
            f"(from={raw_ll_key})"
        )
else:
    print("[WARN] Cannot derive non-normalized perplexity: raw loglikelihood not found.")
PY
