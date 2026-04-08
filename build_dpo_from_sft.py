#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build DPO preference pairs from high-quality SFT data.
        original_answer = extracted.chosen.strip()
        if not original_answer:
Core idea:
- Use the high-quality SFT answer as `response_chosen`, or let a teacher LLM rewrite it into a higher-quality answer.
- Ask a teacher LLM / local model / rule-based corruption to generate a plausible but slightly worse alternative as `response_rejected`.
        chosen = original_answer
- Filter by similarity / length to keep only informative preference pairs.

Input schemas supported (jsonl):
1) conversations: {"conversations": [{"from":"human","value":"..."}, {"from":"gpt","value":"..."}, ...]}
2) DPO-style / custom: {"system":..., "history":..., "question":..., "response":...}
3) Alpaca-like: {"instruction":"...", "input":"...", "output":"..."}
4) Fallbacks: response_chosen/output/answer

Output schema (jsonl):
{"system": "...", "history": [], "question": "...", "response_chosen": "...", "response_rejected": "..."}

Design checklist:
1. Prefer high-quality SFT prompts only.
2. Support either original SFT chosen or teacher-rewritten chosen.
3. Generate 3 rejected candidates and keep the best one after filtering.
4. Filter out too-similar / too-different / too-short candidates.
5. Keep rejected plausible, but weaker than chosen.
6. Use safe noise for degraded rejected answers; do not inject hateful or discriminatory text.
7. Split train/eval by prompt cluster if possible.

Usage:
  python build_dpo_from_sft.py \
    --in_file data/finetune/train/sft_train_490K_rewrite_20K.jsonl \
    --out_file data/reward/dpo_from_sft_20k.jsonl \
        --rejected_mode corrupt \
    --sample_size 20000 \
    --sample_mode random \
    --sample_seed 42 \
        --num_candidates 1

If you want higher-quality rejected answers and accept API cost, use
--rejected_mode model or --rejected_mode hybrid.
If you want a fully local path, use --rejected_mode local_model and
provide --local_model_path.
If you want teacher-rewritten chosen answers, use --pair_mode teacher_chosen.
"""

import argparse
import importlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is expected to be available
    tqdm = None

SYSTEM_PROMPT = (
    "你是用于构造DPO数据集的助手。"
    "请基于给定问题，生成一个看起来合理、相关，但整体质量略逊于高质量参考回答的候选回答。"
    "要求：保持主题一致，尽量不要跑题，不要明显胡编乱造，不要输出免责声明。"
    "可以略微简略、略泛化、略不完整、结构一般，但必须仍然像一个真实模型会给出的回答。"
    "请只输出严格JSON。"
)

IMPROVE_SYSTEM_PROMPT = (
    "你是用于构造DPO数据集的助手。"
    "请在不改变题意和关键事实的前提下，改写并提升给定参考答案。"
    "要求：更专业、更完整、更清晰，但不要凭空增加错误信息。"
    "请只输出严格JSON。"
)


@dataclass
class ExtractedSample:
    system: str
    history: List[List[str]]
    question: str
    chosen: str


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


def append_jsonl_row(handle: Any, row: Dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text)
    return text


def safe_similarity(a: str, b: str) -> float:
    a_norm = re.sub(r"\s+", "", a.strip())
    b_norm = re.sub(r"\s+", "", b.strip())
    if not a_norm or not b_norm:
        return 0.0
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def char_len(text: str) -> int:
    return len(text or "")


def first_nonempty(*values: Any) -> str:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def extract_sample(sample: Dict[str, Any]) -> Optional[ExtractedSample]:
    system = first_nonempty(sample.get("system"), sample.get("system_prompt"))

    # conversations format
    convs = sample.get("conversations")
    if isinstance(convs, list) and convs:
        pairs: List[List[str]] = []
        turn: List[str] = []
        last_valid_index: Optional[int] = None
        for msg in convs:
            if not isinstance(msg, dict):
                continue
            role = msg.get("from")
            value = first_nonempty(msg.get("value"))
            if not value:
                continue
            if role == "human":
                if turn:
                    # malformed conversation; ignore dangling part
                    turn = []
                turn = [value]
            elif role == "gpt":
                if turn:
                    turn.append(value)
                    if len(turn) == 2:
                        pairs.append(turn)
                        last_valid_index = len(pairs) - 1
                        turn = []
                else:
                    # fallback: assistant without a preceding human, treat as chosen only
                    pairs.append(["", value])
        if last_valid_index is not None:
            question, chosen = pairs[last_valid_index]
            if not question or not chosen:
                return None
            history = pairs[:last_valid_index]
            return ExtractedSample(system=system, history=history, question=question, chosen=chosen)

        if pairs:
            question, chosen = pairs[-1]
            if not question or not chosen:
                return None
            history = pairs[:-1]
            return ExtractedSample(system=system, history=history, question=question, chosen=chosen)

    # question/response style
    question = first_nonempty(sample.get("question"), sample.get("prompt"))
    chosen = first_nonempty(
        sample.get("response_chosen"),
        sample.get("response"),
        sample.get("output"),
        sample.get("answer"),
    )
    if question and chosen:
        return ExtractedSample(system=system, history=sample.get("history", []) if isinstance(sample.get("history", []), list) else [], question=question, chosen=chosen)

    # alpaca style
    instruction = first_nonempty(sample.get("instruction"))
    inp = first_nonempty(sample.get("input"))
    if instruction:
        question = instruction if not inp else f"{instruction}\n\n{inp}"
        chosen = first_nonempty(sample.get("output"), sample.get("response"), sample.get("answer"))
        if question and chosen:
            return ExtractedSample(system=system, history=[], question=question, chosen=chosen)

    return None


def clean_model_json(content: str) -> Optional[Dict[str, Any]]:
    content = content.strip()
    if not content:
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(content[start : end + 1])
        except Exception:
            return None
    return None


def build_teacher_prompt(question: str, variant_style: str) -> str:
    return (
        "请根据下面的问题，写一个用于DPO训练的候选回答。\n"
        "要求：\n"
        "1) 与问题主题一致，不要跑题。\n"
        "2) 回答要看起来合理、自然。\n"
        "3) 但整体质量略逊于最佳答案：可以稍微简略、略泛化、略不完整、结构一般。\n"
        "4) 不要明显胡编乱造，不要输出免责声明，不要提到‘作为AI’。\n"
        "5) 风格要求：" + variant_style + "\n"
        "6) 只输出严格JSON：{\"candidate\": \"...\"}\n\n"
        "问题：\n"
        + question
    )


def build_teacher_improve_prompt(question: str, reference_answer: str, variant_style: str) -> str:
    return (
        "请根据下面的问题和参考答案，改写出一个用于DPO训练的高质量回答。\n"
        "要求：\n"
        "1) 保持题意和关键事实一致，不要引入新的错误。\n"
        "2) 相比参考答案，更专业、更清晰、更完整，但不要空洞堆砌。\n"
        "3) 保持自然中文表达，不要输出免责声明，不要提到‘作为AI’。\n"
        "4) 风格要求："
        + variant_style
        + "\n"
        "5) 只输出严格JSON：{\"candidate\": \"...\"}\n\n"
        "问题：\n"
        + question
        + "\n\n参考答案：\n"
        + reference_answer
    )


def call_teacher_json_candidates(
    client: Any,
    model: str,
    user_prompts: List[str],
    temperature: float,
    max_retries: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> List[str]:
    candidates: List[str] = []
    for user_prompt in user_prompts:
        last_err: Optional[Exception] = None
        for r in range(max_retries):
            try:
                rsp = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = (rsp.choices[0].message.content or "").strip()
                obj = clean_model_json(content)
                if obj and isinstance(obj.get("candidate"), str) and obj["candidate"].strip():
                    candidates.append(obj["candidate"].strip())
                    break
                raise ValueError(f"Invalid JSON: {content[:200]}")
            except Exception as e:
                last_err = e
                time.sleep(min(2 ** r, 8))
        else:
            if last_err:
                continue
    return candidates


def call_teacher_candidates(
    client: Any,
    model: str,
    question: str,
    num_candidates: int,
    temperature: float,
    max_retries: int,
) -> List[str]:
    style_pool = [
        "稍微简略，但仍然相关",
        "稍微泛化，细节少一点",
        "稍微不完整，但整体通顺",
        "语气自然，但没有最好答案那么充分",
    ]
    prompts = [build_teacher_prompt(question, style_pool[i % len(style_pool)]) for i in range(num_candidates)]
    return call_teacher_json_candidates(client, model, prompts, temperature, max_retries, system_prompt=SYSTEM_PROMPT)


def call_teacher_improvement_candidates(
    client: Any,
    model: str,
    question: str,
    reference_answer: str,
    num_candidates: int,
    temperature: float,
    max_retries: int,
) -> List[str]:
    style_pool = [
        "更专业，条理更清晰",
        "更完整，少一点口语化",
        "更自然，信息组织更好",
        "更稳健，表达更规范",
    ]
    prompts = [
        build_teacher_improve_prompt(question, reference_answer, style_pool[i % len(style_pool)])
        for i in range(num_candidates)
    ]
    return call_teacher_json_candidates(client, model, prompts, temperature, max_retries, system_prompt=IMPROVE_SYSTEM_PROMPT)


def build_local_prompt(question: str, variant_style: str) -> str:
    return (
        "你是一个中文问答助手。请根据下面的问题，生成一个自然、相关、但不是最优的回答。\n"
        "要求：\n"
        "1) 保持主题一致，不要明显跑题。\n"
        "2) 回答尽量像真实模型输出。\n"
        "3) 可以略简略、略泛化、略不完整，或者细节不够充分。\n"
        "4) 不要输出JSON，不要解释规则，不要提到自己是模型。\n"
        f"5) 风格要求：{variant_style}\n\n"
        "问题：\n"
        + question
    )


def load_local_model_stack(model_path: str, tokenizer_path: Optional[str], load_in_8bit: bool, load_in_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok_path = tokenizer_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    config_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "device_map": "auto",
    }
    if load_in_8bit:
        config_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif load_in_4bit:
        config_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_path, **config_kwargs)
    model.eval()
    return tokenizer, model


def call_local_model_candidates(
    model: Any,
    tokenizer: Any,
    question: str,
    num_candidates: int,
    temperature: float,
    max_new_tokens: int,
) -> List[str]:
    import torch

    style_pool = [
        "稍微简略，但仍然相关",
        "稍微泛化，细节少一点",
        "稍微不完整，但整体通顺",
        "语气自然，但没有最好答案那么充分",
    ]
    candidates: List[str] = []
    prompt_device = model.get_input_embeddings().weight.device
    for i in range(num_candidates):
        style = style_pool[i % len(style_pool)]
        prompt = build_local_prompt(question, style)
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(prompt_device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(prompt_device)

        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.05,
        )
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
        gen_ids = outputs[0][input_ids.shape[-1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if text:
            candidates.append(text)
    return candidates


def call_local_model_candidates_batch(
    model: Any,
    tokenizer: Any,
    questions: List[str],
    num_candidates: int,
    temperature: float,
    max_new_tokens: int,
) -> List[List[str]]:
    import torch

    if not questions:
        return []

    style_pool = [
        "稍微简略，但仍然相关",
        "稍微泛化，细节少一点",
        "稍微不完整，但整体通顺",
        "语气自然，但没有最好答案那么充分",
    ]

    prompts: List[str] = []
    for question in questions:
        for i in range(num_candidates):
            style = style_pool[i % len(style_pool)]
            prompts.append(build_local_prompt(question, style))

    prompt_device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(prompt_device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(prompt_device)

    generation_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=1.05,
    )
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )

    grouped: List[List[str]] = [[] for _ in questions]
    prompt_count = len(prompts)
    for idx in range(prompt_count):
        q_idx = idx // num_candidates
        gen_ids = outputs[idx][input_ids.shape[-1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if text:
            grouped[q_idx].append(text)
    return grouped


BAD_PATTERNS = [
    "作为一个ai",
    "我不能",
    "抱歉",
    "无法",
    "不知道",
    "建议咨询",
    "请提供更多信息",
]


def has_bad_pattern(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in BAD_PATTERNS)


def score_rejected(chosen: str, candidate: str, target_similarity: float, min_len_ratio: float) -> float:
    sim = safe_similarity(chosen, candidate)
    if not candidate.strip():
        return -1e9
    if has_bad_pattern(candidate):
        sim -= 0.15
    len_ratio = max(1, char_len(candidate)) / max(1, char_len(chosen))
    # prefer candidates around target similarity and not too short
    score = 1.0 - abs(sim - target_similarity)
    score += min(len_ratio, 1.5) * 0.1
    if len_ratio < min_len_ratio:
        score -= 0.5
    return score


def corrupt_answer(answer: str) -> str:
    s = answer.strip()
    if not s:
        return s
    rng = random.Random(normalize_text(s)[:32])
    mode = rng.choice(["truncate", "generic", "repeat", "soften"])

    if mode == "truncate":
        cut = max(1, int(len(s) * rng.uniform(0.55, 0.75)))
        s = s[:cut].rstrip()
        if len(s) > 0 and s[-1] not in "。！？!?；;\n":
            s += "..."
        return s

    if mode == "generic":
        cut = max(1, int(len(s) * rng.uniform(0.65, 0.85)))
        prefix = s[:cut].rstrip()
        suffix = "总体思路大致如此，但细节还能进一步展开。"
        if prefix and prefix[-1] not in "。！？!?；;\n":
            prefix += "。"
        return prefix + suffix

    if mode == "repeat":
        sentences = [part.strip() for part in re.split(r"(?<=[。！？!?])\s*", s) if part.strip()]
        if len(sentences) >= 2:
            s = sentences[0] + " " + sentences[-1]
        else:
            s = s[: max(1, int(len(s) * 0.8))]
        return s

    s = re.sub(r"([0-9]+(?:\.[0-9]+)?)", "一些", s)
    s = re.sub(r"([A-Za-z]{4,})", lambda m: m.group(1)[:2] + "xx", s)
    cut = max(1, int(len(s) * rng.uniform(0.7, 0.9)))
    s = s[:cut].rstrip()
    if len(s) > 0 and s[-1] not in "。！？!?；;\n":
        s += "。"
    return s + "整体上可以这样理解。"


def score_teacher_chosen(reference_answer: str, candidate: str, target_similarity: float, min_len_ratio: float) -> float:
    sim = safe_similarity(reference_answer, candidate)
    if not candidate.strip():
        return -1e9
    if has_bad_pattern(candidate):
        return -1e9
    len_ratio = max(1, char_len(candidate)) / max(1, char_len(reference_answer))
    score = 1.0 - abs(sim - target_similarity)
    if len_ratio < min_len_ratio:
        score -= 0.6
    if len_ratio > 1.8:
        score -= 0.2
    score += min(len_ratio, 1.4) * 0.12
    return score


def select_best_teacher_candidate(
    reference_answer: str,
    candidates: List[str],
    target_similarity: float,
    min_similarity: float,
    max_similarity: float,
    min_len_ratio: float,
) -> Optional[str]:
    scored: List[Tuple[float, str, float]] = []
    for cand in candidates:
        sim = safe_similarity(reference_answer, cand)
        if sim < min_similarity or sim > max_similarity:
            continue
        score = score_teacher_chosen(reference_answer, cand, target_similarity, min_len_ratio)
        scored.append((score, cand, sim))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def select_best_rejected_candidate(
    chosen: str,
    candidates: List[str],
    target_similarity: float,
    min_similarity: float,
    max_similarity: float,
    min_len_ratio: float,
) -> Optional[str]:
    scored: List[Tuple[float, str, float]] = []
    for cand in candidates:
        if has_bad_pattern(cand):
            continue
        sim = safe_similarity(chosen, cand)
        if sim < min_similarity or sim > max_similarity:
            continue
        score = score_rejected(chosen, cand, target_similarity, min_len_ratio)
        scored.append((score, cand, sim))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def build_dpo_row(sample: ExtractedSample, rejected: str) -> Dict[str, Any]:
    return {
        "system": sample.system,
        "history": sample.history,
        "question": sample.question,
        "response_chosen": sample.chosen,
        "response_rejected": rejected,
    }


def maybe_sample_rows(rows: List[Dict[str, Any]], sample_size: int, sample_mode: str, sample_seed: int) -> List[Dict[str, Any]]:
    if sample_size <= 0 or sample_size >= len(rows):
        return rows
    n = min(sample_size, len(rows))
    if sample_mode == "head":
        return rows[:n]
    rng = random.Random(sample_seed)
    return rng.sample(rows, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DPO data from high-quality SFT data")
    parser.add_argument("--in_file", type=str, required=True, help="Input jsonl file")
    parser.add_argument("--out_file", type=str, required=True, help="Output jsonl file")
    parser.add_argument(
        "--pair_mode",
        type=str,
        default="sft_chosen",
        choices=["sft_chosen", "teacher_chosen"],
        help="sft_chosen keeps the original SFT answer as chosen; teacher_chosen rewrites the chosen answer with a teacher model and uses the original answer as rejected",
    )
    parser.add_argument("--model", type=str, default="deepseek-chat", help="Teacher model name")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", type=str, default=None, help="API key (or use DEEPSEEK_API_KEY / OPENAI_API_KEY)")
    parser.add_argument("--local_model_path", type=str, default=None, help="Local model path for rejected_mode=local_model")
    parser.add_argument("--local_tokenizer_path", type=str, default=None, help="Tokenizer path for local model mode")
    parser.add_argument("--local_max_new_tokens", type=int, default=256, help="Max new tokens for local rejected generation")
    parser.add_argument("--local_temperature", type=float, default=0.8, help="Temperature for local rejected generation")
    parser.add_argument("--local_load_in_8bit", action="store_true", help="Load local model in 8-bit mode")
    parser.add_argument("--local_load_in_4bit", action="store_true", help="Load local model in 4-bit mode")
    parser.add_argument("--sample_size", type=int, default=0, help="Randomly sample N rows before generation")
    parser.add_argument("--sample_mode", type=str, default="random", help="random|head")
    parser.add_argument("--sample_seed", type=int, default=42, help="Sampling seed")
    parser.add_argument("--start", type=int, default=0, help="Start index after sampling")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N rows, 0 means all")
    parser.add_argument("--num_candidates", type=int, default=3, help="Number of rejected candidates to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for teacher model")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retries per candidate")
    parser.add_argument("--rejected_mode", type=str, default="corrupt", help="model|local_model|corrupt|hybrid")
    parser.add_argument("--target_similarity", type=float, default=0.62, help="Target similarity to chosen for rejected selection")
    parser.add_argument("--min_similarity", type=float, default=0.25, help="Lower similarity bound")
    parser.add_argument("--max_similarity", type=float, default=0.92, help="Upper similarity bound")
    parser.add_argument("--min_len_ratio", type=float, default=0.35, help="Minimum rejected/chosen length ratio")
    parser.add_argument("--teacher_target_similarity", type=float, default=0.80, help="Target similarity for teacher-rewritten chosen answers")
    parser.add_argument("--teacher_min_similarity", type=float, default=0.45, help="Lower similarity bound for teacher-rewritten chosen answers")
    parser.add_argument("--teacher_max_similarity", type=float, default=0.98, help="Upper similarity bound for teacher-rewritten chosen answers")
    parser.add_argument("--teacher_min_len_ratio", type=float, default=0.85, help="Minimum teacher-rewritten chosen/reference length ratio")
    parser.add_argument("--parallel_workers", type=int, default=8, help="Number of parallel workers for API-bound modes")
    parser.add_argument("--local_batch_size", type=int, default=4, help="Batch size for local model generation")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    local_tokenizer = None
    local_model = None
    client = None
    if args.pair_mode == "teacher_chosen":
        if not api_key:
            raise ValueError("Missing API key: teacher_chosen requires --api_key or DEEPSEEK_API_KEY (fallback OPENAI_API_KEY)")
        print("Pair mode=teacher_chosen: the teacher will rewrite the chosen answer; the original SFT answer becomes rejected.")
    elif args.rejected_mode == "corrupt":
        print("Mode=corrupt: offline rejected generation, no API calls, token cost is 0.")
    elif args.rejected_mode == "local_model":
        if not args.local_model_path:
            raise ValueError("Missing --local_model_path for rejected_mode=local_model")
        print(f"Mode=local_model: will generate rejected answers with local model {args.local_model_path}")
    elif args.rejected_mode == "hybrid":
        print("Mode=hybrid: try API first, then fallback to corruption if needed.")
    else:
        print(f"Mode=model: will call API for each sample; cost scales with sample_size x num_candidates.")
    if args.pair_mode == "teacher_chosen" or args.rejected_mode in {"model", "hybrid"}:
        if not api_key:
            if args.rejected_mode == "model":
                raise ValueError("Missing API key: set --api_key or DEEPSEEK_API_KEY (fallback OPENAI_API_KEY)")
        else:
            openai_module = importlib.import_module("openai")
            client = openai_module.OpenAI(api_key=api_key, base_url=args.base_url)
    elif args.rejected_mode == "local_model":
        local_tokenizer, local_model = load_local_model_stack(
            model_path=args.local_model_path,
            tokenizer_path=args.local_tokenizer_path,
            load_in_8bit=args.local_load_in_8bit,
            load_in_4bit=args.local_load_in_4bit,
        )

    rows = read_jsonl(args.in_file)
    rows = maybe_sample_rows(rows, args.sample_size, args.sample_mode, args.sample_seed)
    if args.start > 0:
        rows = rows[args.start :]
    if args.limit > 0:
        rows = rows[: args.limit]

    out_rows: List[Dict[str, Any]] = []
    ok = 0
    wrote = 0

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)

    def process_nonlocal_row(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        extracted = extract_sample(raw)
        if not extracted:
            return None

        original_answer = extracted.chosen.strip()
        if not original_answer:
            return None

        if args.pair_mode == "teacher_chosen":
            if client is None:
                return None

            candidates = call_teacher_improvement_candidates(
                client=client,
                model=args.model,
                question=extracted.question,
                reference_answer=original_answer,
                num_candidates=args.num_candidates,
                temperature=args.temperature,
                max_retries=args.max_retries,
            )
            chosen = select_best_teacher_candidate(
                reference_answer=original_answer,
                candidates=candidates,
                target_similarity=args.teacher_target_similarity,
                min_similarity=args.teacher_min_similarity,
                max_similarity=args.teacher_max_similarity,
                min_len_ratio=args.teacher_min_len_ratio,
            )
            if not chosen:
                return None

            rejected = original_answer
            sim = safe_similarity(chosen, rejected)
            len_ratio = max(1, char_len(rejected)) / max(1, char_len(chosen))
            if sim < args.teacher_min_similarity or sim > args.teacher_max_similarity or len_ratio < args.teacher_min_len_ratio:
                return None
            if normalize_text(chosen) == normalize_text(rejected):
                return None
            return build_dpo_row(
                ExtractedSample(system=extracted.system, history=extracted.history, question=extracted.question, chosen=chosen),
                rejected,
            )

        chosen = original_answer
        rejected = ""

        if args.rejected_mode in {"model", "hybrid"} and client is not None:
            candidates = call_teacher_candidates(
                client=client,
                model=args.model,
                question=extracted.question,
                num_candidates=args.num_candidates,
                temperature=args.temperature,
                max_retries=args.max_retries,
            )
            rejected = select_best_rejected_candidate(
                chosen=chosen,
                candidates=candidates,
                target_similarity=args.target_similarity,
                min_similarity=args.min_similarity,
                max_similarity=args.max_similarity,
                min_len_ratio=args.min_len_ratio,
            ) or ""

        if not rejected and args.rejected_mode in {"corrupt", "hybrid"}:
            rejected = corrupt_answer(chosen)

        if not rejected:
            return None

        sim = safe_similarity(chosen, rejected)
        len_ratio = max(1, char_len(rejected)) / max(1, char_len(chosen))
        if sim < args.min_similarity or sim > args.max_similarity or len_ratio < args.min_len_ratio:
            return None
        if normalize_text(chosen) == normalize_text(rejected):
            return None

        return build_dpo_row(extracted, rejected)

    with open(args.out_file, "w", encoding="utf-8") as out_f:
        if args.rejected_mode == "local_model" and local_model is not None and local_tokenizer is not None:
            batch_size = max(1, args.local_batch_size)
            batch_range = range(0, len(rows), batch_size)
            batch_progress = tqdm(batch_range, desc="处理DPO样本", unit="批", total=(len(rows) + batch_size - 1) // batch_size, leave=False) if tqdm else batch_range

            try:
                for start_idx in batch_progress:
                    batch_raws = rows[start_idx : start_idx + batch_size]
                    extracted_items: List[ExtractedSample] = []
                    questions: List[str] = []

                    for raw in batch_raws:
                        extracted = extract_sample(raw)
                        if not extracted:
                            continue
                        original_answer = extracted.chosen.strip()
                        if not original_answer:
                            continue
                        extracted_items.append(extracted)
                        questions.append(extracted.question)

                    if not questions:
                        continue

                    candidate_groups = call_local_model_candidates_batch(
                        model=local_model,
                        tokenizer=local_tokenizer,
                        questions=questions,
                        num_candidates=args.num_candidates,
                        temperature=args.local_temperature,
                        max_new_tokens=args.local_max_new_tokens,
                    )

                    for extracted, candidates in zip(extracted_items, candidate_groups):
                        chosen = extracted.chosen.strip()
                        rejected = select_best_rejected_candidate(
                            chosen=chosen,
                            candidates=candidates,
                            target_similarity=args.target_similarity,
                            min_similarity=args.min_similarity,
                            max_similarity=args.max_similarity,
                            min_len_ratio=args.min_len_ratio,
                        )
                        if not rejected:
                            continue
                        sim = safe_similarity(chosen, rejected)
                        len_ratio = max(1, char_len(rejected)) / max(1, char_len(chosen))
                        if sim < args.min_similarity or sim > args.max_similarity or len_ratio < args.min_len_ratio:
                            continue
                        if normalize_text(chosen) == normalize_text(rejected):
                            continue
                        row = build_dpo_row(extracted, rejected)
                        out_rows.append(row)
                        append_jsonl_row(out_f, row)
                        wrote += 1
                        ok += 1
                        if wrote % 20 == 0:
                            out_f.flush()
            except KeyboardInterrupt:
                out_f.flush()
                print(f"Interrupted. partial output saved to {args.out_file} (ok={ok}, wrote={wrote})")
                raise
        else:
            use_parallel = args.parallel_workers > 1 and (args.pair_mode == "teacher_chosen" or args.rejected_mode in {"model", "hybrid"})
            progress_total = len(rows)

            try:
                if use_parallel:
                    worker_count = min(args.parallel_workers, max(1, len(rows)))
                    with ThreadPoolExecutor(max_workers=worker_count) as executor:
                        iterator = executor.map(process_nonlocal_row, rows)
                        iterator = tqdm(iterator, desc="处理DPO样本", unit="条", total=progress_total, leave=False) if tqdm else iterator
                        for row in iterator:
                            if not row:
                                continue
                            out_rows.append(row)
                            append_jsonl_row(out_f, row)
                            wrote += 1
                            ok += 1
                            if wrote % 20 == 0:
                                out_f.flush()
                else:
                    progress = tqdm(rows, desc="处理DPO样本", unit="条", total=progress_total, leave=False) if tqdm else rows
                    for raw in progress:
                        row = process_nonlocal_row(raw)
                        if not row:
                            continue
                        out_rows.append(row)
                        append_jsonl_row(out_f, row)
                        wrote += 1
                        ok += 1
                        if wrote % 20 == 0:
                            out_f.flush()
            except KeyboardInterrupt:
                out_f.flush()
                print(f"Interrupted. partial output saved to {args.out_file} (ok={ok}, wrote={wrote})")
                raise

    skipped = len(rows) - wrote
    print(f"Done. input={len(rows)}, ok={ok}, skipped={skipped}, wrote={wrote}, out={args.out_file}")


if __name__ == "__main__":
    main()
