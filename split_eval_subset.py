#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Split SFT/DPO JSONL data into train/eval subsets and export SFT-style eval data for PPL tasks.

Main goals:
1) Split an input JSONL dataset into train/eval subsets by ratio (e.g. 0.5%-1%).
2) Keep raw split files for SFT/DPO training validation.
3) Convert eval subset into conversations-format JSONL for `eval_tasks/football_sft_ppl.yaml`.

Supported input schemas:
- SFT conversations: {"conversations": [{"from":"human","value":"..."}, {"from":"gpt","value":"..."}, ...]}
- DPO style: {"question":"...", "response_chosen":"...", "response_rejected":"...", ...}
- Generic QA: question/answer, query/response, instruction/output, prompt/response
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FOOTBALL_KEYWORDS = [
    "足球", "国足", "中超", "英超", "西甲", "意甲", "德甲", "法甲", "欧冠", "欧联",
    "世界杯", "世预赛", "亚洲杯", "点球", "越位", "前锋", "中场", "后卫", "门将", "主帅",
    "球员", "射门", "进球", "助攻", "战术", "阵型", "伤停补时", "角球", "任意球", "VAR",
    "football", "soccer", "premier league", "laliga", "serie a", "bundesliga", "ligue 1",
    "champions league", "world cup", "fifa", "goal", "assist", "offside", "penalty",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    # Read JSONL line-by-line to avoid loading malformed lines silently.
    # We fail fast with exact line number for easier dataset debugging.
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {i} in {path}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    # Always ensure parent directory exists so callers can pass new paths safely.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_nonempty(*values: Any) -> str:
    # Utility: pick the first non-empty string across multiple candidate fields.
    # This is used to support heterogeneous input schemas.
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def extract_prompt_answer(row: Dict[str, Any], dpo_answer_source: str) -> Optional[Tuple[str, str]]:
    # 1) Preferred path: SFT conversations schema.
    # We intentionally use the first human turn + first assistant turn after it,
    # which matches the ppl task template expecting a single QA pair.
    # conversations format
    convs = row.get("conversations")
    if isinstance(convs, list):
        prompt = ""
        answer = ""
        for msg in convs:
            if not isinstance(msg, dict):
                continue
            role = first_nonempty(msg.get("from")).lower()
            value = first_nonempty(msg.get("value"))
            if not value:
                continue
            if role in {"human", "user"} and not prompt:
                prompt = value
                continue
            if role in {"gpt", "assistant"} and prompt:
                answer = value
                break
        if prompt and answer:
            return prompt, answer

    # 2) DPO and generic QA schema fallback.
    # For DPO rows we can choose chosen/rejected as target answer to control
    # evaluation data quality and expected perplexity behavior.
    question = first_nonempty(row.get("question"), row.get("prompt"), row.get("instruction"), row.get("query"))
    chosen = first_nonempty(row.get("response_chosen"), row.get("chosen"))
    rejected = first_nonempty(row.get("response_rejected"), row.get("rejected"))
    response = first_nonempty(row.get("response"), row.get("answer"), row.get("output"))

    if question:
        if dpo_answer_source == "chosen" and chosen:
            return question, chosen
        if dpo_answer_source == "rejected" and rejected:
            return question, rejected
        if response:
            return question, response
        if chosen:
            return question, chosen

    return None


def build_conversation_row(prompt: str, answer: str) -> Dict[str, Any]:
    # Convert any extracted pair into the exact schema consumed by:
    # eval_tasks/football_sft_ppl.yaml -> conversations[0].value / conversations[1].value
    return {
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": answer},
        ]
    }


def is_football_related(prompt: str, answer: str) -> bool:
    # Lightweight domain filter: keyword rule over prompt+answer.
    # This is intentionally simple and deterministic for reproducibility.
    text = f"{prompt}\n{answer}".lower()
    return any(keyword.lower() in text for keyword in FOOTBALL_KEYWORDS)


def format_k_name(sample_count: int) -> str:
    # Convert absolute sample count to user-friendly K-based file name.
    # Examples: 500 -> sft_eval_0.5K.jsonl, 1000 -> sft_eval_1K.jsonl.
    k_value = sample_count / 1000.0
    if k_value.is_integer():
        k_str = str(int(k_value))
    else:
        # Keep one decimal for names like 0.5K / 1.2K
        k_str = f"{k_value:.1f}".rstrip("0").rstrip(".")
    return f"sft_eval_{k_str}K.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split SFT/DPO data and build football PPL eval subset")
    parser.add_argument("--in_file", type=str, required=True, help="Input JSONL file path")
    parser.add_argument("--train_out", type=str, default="", help="Raw train split output path")
    parser.add_argument("--eval_out", type=str, default="", help="Raw eval split output path")
    parser.add_argument(
        "--ppl_eval_out",
        type=str,
        default="data/finetune/sft_eval_10K.jsonl",
        help="Conversations-format eval file consumed by eval_tasks/football_sft_ppl.yaml",
    )
    parser.add_argument("--eval_ratio", type=float, default=0.01, help="Eval split ratio, e.g. 0.005 or 0.01")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--min_eval_samples", type=int, default=1, help="Minimum eval sample count")
    parser.add_argument("--max_eval_samples", type=int, default=0, help="Maximum eval sample count, 0 means no limit")
    parser.add_argument(
        "--football_only",
        action="store_true",
        help="Filter converted eval rows by football keywords for domain-specific PPL evaluation",
    )
    parser.add_argument(
        "--dpo_answer_source",
        type=str,
        default="chosen",
        choices=["chosen", "rejected"],
        help="When input is DPO-style data, use chosen/rejected as target answer in PPL eval rows",
    )
    parser.add_argument(
        "--also_write_k_name",
        action="store_true",
        help="Also write a second PPL eval file named sft_eval_*K.jsonl based on sample count",
    )
    parser.add_argument("--dry_run", action="store_true", help="Only print stats, do not write files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    in_path = Path(args.in_file)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    if not (0 < args.eval_ratio < 1):
        raise ValueError("--eval_ratio must be between 0 and 1")

    # Read all rows first, then perform deterministic shuffle+split.
    # Determinism is controlled by --seed to make experiments reproducible.
    rows = read_jsonl(in_path)
    if not rows:
        raise ValueError(f"No valid rows in input file: {in_path}")

    indices = list(range(len(rows)))
    random.seed(args.seed)
    random.shuffle(indices)

    # Compute eval subset size with hard guards:
    # - never less than min_eval_samples
    # - optionally capped by max_eval_samples
    # - never consume full dataset (keep at least one training sample)
    eval_n = max(args.min_eval_samples, int(len(rows) * args.eval_ratio))
    if args.max_eval_samples > 0:
        eval_n = min(eval_n, args.max_eval_samples)
    if eval_n >= len(rows):
        eval_n = max(1, len(rows) - 1)

    eval_indices = set(indices[:eval_n])
    # Keep raw rows unchanged for train/eval split artifacts so they remain
    # directly usable by original SFT/DPO trainers.
    train_rows = [row for i, row in enumerate(rows) if i not in eval_indices]
    eval_rows = [row for i, row in enumerate(rows) if i in eval_indices]

    ppl_rows: List[Dict[str, Any]] = []
    conversion_fail = 0
    domain_filtered = 0

    for row in eval_rows:
        # Convert each eval row into single-turn conversations format for ppl eval.
        pair = extract_prompt_answer(row, args.dpo_answer_source)
        if pair is None:
            conversion_fail += 1
            continue
        prompt, answer = pair
        if args.football_only and not is_football_related(prompt, answer):
            domain_filtered += 1
            continue
        ppl_rows.append(build_conversation_row(prompt, answer))

    print(f"[INFO] Input rows: {len(rows)}")
    print(f"[INFO] Train rows: {len(train_rows)}")
    print(f"[INFO] Eval rows (raw split): {len(eval_rows)}")
    print(f"[INFO] PPL eval rows (converted): {len(ppl_rows)}")
    print(f"[INFO] Conversion failed rows: {conversion_fail}")
    if args.football_only:
        print(f"[INFO] Domain filtered rows: {domain_filtered}")

    if args.dry_run:
        # Dry-run mode is useful to tune ratio/filtering before overwriting files.
        print("[INFO] Dry-run enabled, no files written.")
        return

    # Default outputs are colocated with input file if caller does not specify.
    default_train_out = in_path.with_name(f"{in_path.stem}_train_split.jsonl")
    default_eval_out = in_path.with_name(f"{in_path.stem}_eval_split.jsonl")
    train_out = Path(args.train_out) if args.train_out else default_train_out
    eval_out = Path(args.eval_out) if args.eval_out else default_eval_out
    ppl_out = Path(args.ppl_eval_out)

    write_jsonl(train_out, train_rows)
    write_jsonl(eval_out, eval_rows)
    write_jsonl(ppl_out, ppl_rows)

    print(f"[OK] Wrote raw train split: {train_out}")
    print(f"[OK] Wrote raw eval split: {eval_out}")
    print(f"[OK] Wrote PPL eval file: {ppl_out}")

    if args.also_write_k_name:
        # Optional convenience copy with size-encoded filename for quick selection.
        k_name = format_k_name(len(ppl_rows))
        k_path = ppl_out.parent / k_name
        write_jsonl(k_path, ppl_rows)
        print(f"[OK] Wrote K-name PPL eval file: {k_path}")


if __name__ == "__main__":
    main()
