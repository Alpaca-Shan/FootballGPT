#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch rewrite scripted prompts into natural human prompts with a teacher LLM.

Supported input schemas (jsonl):
1) DPO-like: {"system":..., "history":..., "question":..., ...}
2) SFT sharegpt: {"conversations": [{"from":"human","value":"..."}, ...]}
3) Alpaca-like: {"instruction":"...", "input":"...", ...}

Output keeps original fields and rewrites only the prompt field.
Original prompt text is backed up in: "script_prompt_raw".

Usage example (DeepSeek):
    export DEEPSEEK_API_KEY=xxx
  python distill_rewrite_prompts.py \
    --in_file data/finetune/train/sft_train_490K.jsonl \
    --out_file data/finetune/train/sft_train_490K_rewrite.jsonl \
        --model deepseek-chat \
        --base_url https://api.deepseek.com/v1

For local OpenAI-compatible server (e.g. openai_api.py):
  python distill_rewrite_prompts.py \
    --in_file data/reward/dpo_zh_500.jsonl \
    --out_file data/reward/dpo_zh_500_rewrite.jsonl \
    --model gpt-3.5-turbo \
    --base_url http://127.0.0.1:8000/v1 \
    --api_key not-needed
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


REWRITE_SYSTEM_PROMPT = (
    "你是用于大模型训练的数据蒸馏助手。"
    "请将脚本化、模板化的低质量Prompt改写为自然、真实、口语化的人类提问。"
    "必须保留原始任务意图、关键约束和领域事实。"
    "当提供参考回答时，你需要利用它反推任务目标、信息粒度、输出格式和语气要求。"
    "尽可能把可识别的关键情境要素（时间、地点、人物/对象、事件背景）融入新Prompt。"
    "若原文未提供这些要素，不要臆造。"
    "但不要把回答中的具体内容直接泄露到新Prompt中。"
    "不要回答任务本身，只做Prompt改写。"
    "输出必须是严格JSON。"
)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception as e:
                raise ValueError(f"Invalid JSON on line {line_no}: {e}")
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_prompt_ref(sample: Dict[str, Any]) -> Tuple[str, Tuple[str, Optional[int]]]:
    """
    Return (prompt_text, ref)
      - ref indicates where to put rewritten prompt back
      - ("question", None) or ("instruction", None) or ("conversations", idx)
    """
    if isinstance(sample.get("question"), str) and sample["question"].strip():
        return sample["question"], ("question", None)

    convs = sample.get("conversations")
    if isinstance(convs, list):
        for i, msg in enumerate(convs):
            if isinstance(msg, dict) and msg.get("from") == "human" and isinstance(msg.get("value"), str):
                v = msg["value"].strip()
                if v:
                    return msg["value"], ("conversations", i)

    if isinstance(sample.get("instruction"), str) and sample["instruction"].strip():
        inp = sample.get("input", "")
        if isinstance(inp, str) and inp.strip():
            return f"{sample['instruction']}\n\n{inp}", ("instruction", None)
        return sample["instruction"], ("instruction", None)

    raise ValueError("No supported prompt field found: question/conversations/instruction")


def extract_answer_context(sample: Dict[str, Any], mode: str = "auto") -> str:
    """Pick a response text as optional context for prompt rewrite."""
    if mode not in {"auto", "chosen", "rejected", "output", "gpt"}:
        mode = "auto"

    def first_gpt_from_conversations() -> str:
        convs = sample.get("conversations")
        if isinstance(convs, list):
            for msg in convs:
                if isinstance(msg, dict) and msg.get("from") == "gpt" and isinstance(msg.get("value"), str):
                    v = msg["value"].strip()
                    if v:
                        return v
        return ""

    if mode == "chosen":
        return str(sample.get("response_chosen", "") or "")
    if mode == "rejected":
        return str(sample.get("response_rejected", "") or "")
    if mode == "output":
        return str(sample.get("output", "") or "")
    if mode == "gpt":
        return first_gpt_from_conversations()

    # auto mode
    for key in ["response_chosen", "output"]:
        v = sample.get(key)
        if isinstance(v, str) and v.strip():
            return v
    v = first_gpt_from_conversations()
    if v:
        return v
    return ""


def build_rewrite_user_prompt(
    script_prompt: str,
    style: str,
    keep_length: bool,
    answer_context: str = "",
) -> str:
    length_rule = "尽量与原长度接近。" if keep_length else "长度可适度变化。"
    text = (
        "请将下面的脚本化Prompt改写为自然的人类表达。\n"
        "要求：\n"
        "1) 保留原始任务意图、关键约束、关键实体，不改变任务目标。\n"
        "2) 提升可读性与真实感，减少模板痕迹。\n"
        "3) 风格要求：" + style + "\n"
        "4) " + length_rule + "\n"
        "5) 不要输出答案，只输出改写后的Prompt。\n"
        "6) 输出严格JSON：{\"human_prompt\": \"...\"}\n\n"
        "情境增强要求：\n"
        "A) 优先融入可抽取的时间、地点、人物/对象、事件背景等信息。\n"
        "B) 若存在多个候选情境，以最确定的信息为准；不确定则省略。\n"
        "C) 不得编造时间地点人物。\n\n"
        "原始Prompt：\n"
        + script_prompt
    )
    if answer_context.strip():
        text += (
            "\n\n对应参考回答（请据此反推任务意图、粒度、格式与语气，不可照抄，不要泄露到新Prompt中）：\n"
            + answer_context
        )
        text += (
            "\n\n额外要求：\n"
            "7) 若原Prompt过于抽象，请补齐必要约束（如输出结构、步骤数、风格）。\n"
            "8) 不得凭空新增与任务无关的领域事实；以原Prompt和参考回答共同约束改写。\n"
            "9) 若原Prompt与参考回答存在轻微冲突，优先保留任务目标并用更清晰表述化解冲突。\n"
            "10) 在可确定时，把回答中可验证的时间/地点/对象线索提炼为任务上下文并融入新Prompt。\n"
        )
    return text


def parse_json_text(s: str) -> Optional[Dict[str, Any]]:
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass

    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(s[start : end + 1])
        except Exception:
            return None
    return None


def rewrite_one(
    client: OpenAI,
    model: str,
    script_prompt: str,
    style: str,
    keep_length: bool,
    answer_context: str,
    temperature: float,
    max_retries: int,
) -> str:
    user_prompt = build_rewrite_user_prompt(
        script_prompt=script_prompt,
        style=style,
        keep_length=keep_length,
        answer_context=answer_context,
    )
    last_err: Optional[Exception] = None

    for i in range(max_retries):
        try:
            rsp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (rsp.choices[0].message.content or "").strip()
            obj = parse_json_text(content)
            if obj and isinstance(obj.get("human_prompt"), str) and obj["human_prompt"].strip():
                return obj["human_prompt"].strip()
            raise ValueError(f"Model output invalid JSON: {content[:200]}")
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** i, 8))

    raise RuntimeError(f"Rewrite failed after retries: {last_err}")


def put_back(sample: Dict[str, Any], ref: Tuple[str, Optional[int]], rewritten: str) -> Dict[str, Any]:
    key, idx = ref
    out = dict(sample)

    if key == "question":
        out["script_prompt_raw"] = sample.get("question", "")
        out["question"] = rewritten
        return out

    if key == "instruction":
        out["script_prompt_raw"] = sample.get("instruction", "")
        out["instruction"] = rewritten
        # clear input to avoid duplicated intent after merge rewrite
        if "input" in out:
            out["input"] = ""
        return out

    if key == "conversations" and idx is not None:
        convs = list(sample.get("conversations", []))
        msg = dict(convs[idx])
        out["script_prompt_raw"] = msg.get("value", "")
        msg["value"] = rewritten
        convs[idx] = msg
        out["conversations"] = convs
        return out

    raise ValueError("Unsupported put_back target")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite scripted prompts for data distillation")
    parser.add_argument("--in_file", type=str, required=True, help="Input jsonl file")
    parser.add_argument("--out_file", type=str, required=True, help="Output jsonl file")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="Teacher model name")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", type=str, default=None, help="API key (or use DEEPSEEK_API_KEY / OPENAI_API_KEY)")
    parser.add_argument("--style", type=str, default="自然、简洁、贴近真实用户口语表达的中文", help="Rewrite style")
    parser.add_argument("--keep_length", action="store_true", help="Keep rewritten length close to original")
    parser.add_argument("--use_answer_context", action="store_true", help="Use paired answer as rewrite context")
    parser.add_argument("--answer_context_mode", type=str, default="auto", help="auto|chosen|rejected|output|gpt")
    parser.add_argument("--max_answer_chars", type=int, default=400, help="Max chars kept from answer context")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retries per sample")
    parser.add_argument("--start", type=int, default=0, help="Start index (0-based)")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N samples, 0 means all")
    parser.add_argument("--sample_size", type=int, default=0, help="Randomly sample N rows from input before rewrite")
    parser.add_argument("--sample_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--sample_mode", type=str, default="random", help="random|head")
    parser.add_argument("--concurrency", type=int, default=8, help="Number of parallel rewrite requests")
    parser.add_argument("--flush_every", type=int, default=20, help="Flush results to disk every N completed rows")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing API key: set --api_key or DEEPSEEK_API_KEY (fallback OPENAI_API_KEY)")

    rows = read_jsonl(args.in_file)
    if args.sample_size > 0:
        n = min(args.sample_size, len(rows))
        if args.sample_mode == "head":
            rows = rows[:n]
        else:
            rng = random.Random(args.sample_seed)
            rows = rng.sample(rows, n)
        print(f"Sampled {len(rows)} rows from input by mode={args.sample_mode}, seed={args.sample_seed}")

    total = len(rows)
    start = max(args.start, 0)
    end = total if args.limit <= 0 else min(total, start + args.limit)

    if os.path.exists(args.out_file):
        os.remove(args.out_file)

    client = OpenAI(api_key=api_key, base_url=args.base_url)

    ok = 0
    skipped = 0
    pending_rows: List[Dict[str, Any]] = []

    def build_row(row: Dict[str, Any]) -> Dict[str, Any]:
        script_prompt, ref = extract_prompt_ref(row)
        answer_context = ""
        if args.use_answer_context:
            answer_context = extract_answer_context(row, mode=args.answer_context_mode).strip()
            if args.max_answer_chars > 0:
                answer_context = answer_context[: args.max_answer_chars]
        rewritten = rewrite_one(
            client=client,
            model=args.model,
            script_prompt=script_prompt,
            style=args.style,
            keep_length=args.keep_length,
            answer_context=answer_context,
            temperature=args.temperature,
            max_retries=args.max_retries,
        )
        return put_back(row, ref, rewritten)

    work_items: List[Tuple[int, Dict[str, Any]]] = [
        (i, row)
        for i, row in enumerate(rows)
        if start <= i < end
    ]

    if not work_items:
        write_jsonl(args.out_file, [])
        print(f"Done. total={total}, processed=0, ok=0, skipped=0, out={args.out_file}")
        return

    with ThreadPoolExecutor(max_workers=max(args.concurrency, 1)) as executor:
        future_to_index = {
            executor.submit(build_row, row): i
            for i, row in work_items
        }

        for completed, future in enumerate(as_completed(future_to_index), start=1):
            index = future_to_index[future]
            row = rows[index]
            try:
                pending_rows.append(future.result())
                ok += 1
            except Exception as e:
                err_row = dict(row)
                err_row["distill_error"] = str(e)
                pending_rows.append(err_row)
                skipped += 1

            if len(pending_rows) >= max(args.flush_every, 1):
                append_jsonl(args.out_file, pending_rows)
                pending_rows.clear()

            if completed % max(args.flush_every, 1) == 0:
                print(f"Processed {completed} / {len(work_items)} (ok={ok}, skipped={skipped})")

    append_jsonl(args.out_file, pending_rows)
    print(
        f"Done. total={total}, processed={end-start}, ok={ok}, skipped={skipped}, out={args.out_file}"
    )


if __name__ == "__main__":
    main()
