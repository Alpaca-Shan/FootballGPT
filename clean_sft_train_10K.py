#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean sft_train_10K-style conversation data.

This script keeps the first human turn and the last GPT turn from each record,
then writes a cleaned JSONL file next to the source file by default.

Usage:
  python clean_sft_train_10K.py \
    --in_file data/finetune/train/sft_train_10K.jsonl \
    --out_file data/finetune/train/sft_train_10K_cleaned.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except Exception as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}")
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_nonempty(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def extract_system(sample: Dict[str, Any]) -> str:
    return first_nonempty(sample.get("system"), sample.get("system_prompt"))


def clean_record(sample: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    conversations = sample.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        return None, "missing_conversations"

    first_human: Optional[str] = None
    last_gpt: Optional[str] = None
    human_count = 0
    gpt_count = 0

    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        role = first_nonempty(turn.get("from")).lower()
        value = first_nonempty(turn.get("value"))
        if not value:
            continue
        if role in {"human", "user"}:
            human_count += 1
            if first_human is None:
                first_human = value
        elif role in {"gpt", "assistant"}:
            gpt_count += 1
            last_gpt = value

    if not first_human:
        return None, "no_human_turn"
    if not last_gpt:
        return None, "no_gpt_turn"

    cleaned: Dict[str, Any] = {}
    system = extract_system(sample)
    if system:
        cleaned["system"] = system
    cleaned["conversations"] = [
        {"from": "human", "value": first_human},
        {"from": "gpt", "value": last_gpt},
    ]

    if human_count > 1 or gpt_count > 1:
        reason = "multi_turn"
    else:
        reason = "single_turn"
    return cleaned, reason


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean SFT conversation data by keeping the first human and last GPT turn.")
    parser.add_argument(
        "--in_file",
        type=str,
        default="data/finetune/train/sft_train_10K.jsonl",
        help="Input JSONL file.",
    )
    parser.add_argument(
        "--out_file",
        type=str,
        default="data/finetune/train/sft_train_10K_cleaned.jsonl",
        help="Output JSONL file. Defaults to the same folder as the input.",
    )
    args = parser.parse_args()

    input_path = Path(args.in_file)
    output_path = Path(args.out_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(str(input_path))

    cleaned_rows: List[Dict[str, Any]] = []
    stats = Counter()
    for row in rows:
        cleaned, reason = clean_record(row)
        stats[reason] += 1
        if cleaned is not None:
            cleaned_rows.append(cleaned)

    write_jsonl(str(output_path), cleaned_rows)

    print(f"input={len(rows)}")
    print(f"output={len(cleaned_rows)}")
    print(f"multi_turn={stats['multi_turn']}")
    print(f"single_turn={stats['single_turn']}")
    print(f"skipped_missing_conversations={stats['missing_conversations']}")
    print(f"skipped_no_human={stats['no_human_turn']}")
    print(f"skipped_no_gpt={stats['no_gpt_turn']}")
    print(f"saved_to={output_path}")


if __name__ == "__main__":
    main()