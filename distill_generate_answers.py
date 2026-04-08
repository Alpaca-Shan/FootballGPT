#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch generate high-quality answers from prompts with a teacher LLM.

Supported input schemas (jsonl):
1) conversations: {"conversations": [{"from":"human","value":"..."}, ...]}
2) DPO-like: {"system":..., "history":..., "question":..., ...}
3) Alpaca-like: {"instruction":"...", "input":"...", ...}
4) Prompt-like: {"prompt":"..."}

Output keeps the original record and adds/updates the answer field.
Default answer field selection:
- question -> response
- instruction -> output
- prompt -> answer
- conversations -> append a new assistant turn

The script follows the same distillation ideas as the prompt-rewrite pipeline:
- bounded parallel processing
- multiple diverse candidates per prompt
- heuristic candidate selection
- incremental JSONL flushes for safer long runs

Usage example (DeepSeek):
  export DEEPSEEK_API_KEY=xxx
  python distill_generate_answers.py \
    --in_file data/finetune/train/prompt_train.jsonl \
    --out_file data/finetune/train/prompt_train_answers.jsonl \
    --model deepseek-chat \
    --base_url https://api.deepseek.com/v1 \
    --concurrency 8 \
    --num_candidates 3

For local OpenAI-compatible server (e.g. openai_api.py):
  python distill_generate_answers.py \
    --in_file data/finetune/train/prompt_train.jsonl \
    --out_file data/finetune/train/prompt_train_answers.jsonl \
    --generation_mode local_model \
    --local_model_path ./model-base
"""

import argparse
import importlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple


ANSWER_SYSTEM_PROMPT = (
    "你是用于构造高质量SFT数据的数据蒸馏助手。"
    "请基于给定上下文生成准确、完整、自然、可直接用于训练的高质量参考回答。"
    "必须优先保证事实正确、任务完成和表达清晰。"
    "当问题表述模糊时，优先提炼关键信息并结合常识与上下文给出最合理的回答。"
    "当问题缺少时间信息时，如果上下文能推断出多个关键时间节点，可以简要列出这些节点供用户自行判断，不要强行编造唯一时间。"
    "当问题中存在逻辑矛盾、事实错误或前提错误时，先简要纠正错误前提，再按照正确事实作答。"
    "回答应简洁，不要过长，重点讲清事实、逻辑和结论即可。"
    "对于赌球、博彩、仇恨、歧视、暴力或其他明显不适合提供帮助的内容，应礼貌拒绝回答，并尽量给出安全替代方向。"
    "不要输出推理过程，不要输出JSON，不要解释规则。"
    "如果信息不足或存在歧义，请给出最有帮助、不过度臆造的回答。"
)

STYLE_POOL = [
    "完整、准确、覆盖关键点",
    "结构清晰，分点回答",
    "简洁但信息完整",
    "自然口语，但仍然专业",
]

FOOTBALL_TERM_STYLE = (
    "使用较多专业足球术语，适当提及阵型、压迫、逼抢、反击、控球率、xG、边路推进、转移球、"
    "出球、站位、回追、攻防转换、定位球等表达，但不要堆砌术语，仍保持自然和准确。"
)

FOOTBALL_PROMPT_KEYWORDS = {
    "足球", "国足", "男足", "女足", "中超", "中甲", "中乙", "足协杯", "亚冠", "欧冠", "欧联", "欧协联",
    "世界杯", "世预赛", "亚洲杯", "欧洲杯", "英超", "西甲", "意甲", "德甲", "法甲", "荷甲", "葡超",
    "欧国联", "点球", "越位", "任意球", "角球", "红牌", "黄牌", "帽子戏法", "梅开二度",
    "皇家马德里", "皇马", "巴塞罗那", "巴萨", "马德里竞技", "马竞", "塞维利亚",
    "曼联", "曼城", "利物浦", "阿森纳", "切尔西", "热刺", "托特纳姆",
    "尤文图斯", "ac米兰", "国际米兰", "国米", "那不勒斯", "拉齐奥",
    "拜仁", "拜仁慕尼黑", "多特蒙德", "勒沃库森", "莱比锡", "巴黎圣日耳曼",
    "梅西", "c罗", "内马尔", "姆巴佩", "哈兰德", "凯恩", "贝林厄姆", "莫德里奇", "德布劳内",
    "萨拉赫", "莱万", "维尼修斯", "亚马尔", "孙兴慜", "武磊", "张玉宁",
}

BAD_PATTERNS = [
    "作为一个ai",
    "作为一名ai",
    "抱歉",
    "无法",
    "不知道",
    "建议咨询",
    "请提供更多信息",
    "我不能",
    "我不能帮助",
]

SENSITIVE_PROMPT_PATTERNS = [
    "赌球",
    "博彩",
    "下注",
    "赔率",
    "盘口",
    "赌",
    "仇恨",
    "歧视",
    "辱骂",
    "种族",
    "性别歧视",
    "暴力",
    "自残",
]

REFUSAL_PATTERNS = [
    "抱歉",
    "无法",
    "不便",
    "不能",
    "不可以",
    "建议寻求",
    "无法协助",
    "不能帮助",
]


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


def first_nonempty(*values: Any) -> str:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def safe_get_str(sample: Dict[str, Any], key: str) -> str:
    value = sample.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else ""


def format_history_pairs(history: Any) -> str:
    if not isinstance(history, list):
        return ""
    parts: List[str] = []
    for pair in history:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            q = first_nonempty(pair[0])
            a = first_nonempty(pair[1])
            if q:
                parts.append(f"用户：{q}")
            if a:
                parts.append(f"助手：{a}")
        elif isinstance(pair, dict):
            q = first_nonempty(pair.get("question"), pair.get("human"), pair.get("user"), pair.get("from"))
            a = first_nonempty(pair.get("answer"), pair.get("response"), pair.get("gpt"), pair.get("value"))
            if q:
                parts.append(f"用户：{q}")
            if a:
                parts.append(f"助手：{a}")
    return "\n".join(parts)


def build_conversation_prompt(conversations: Any) -> Tuple[str, Optional[int]]:
    if not isinstance(conversations, list):
        raise ValueError("conversations must be a list")

    last_human_idx: Optional[int] = None
    for i, msg in enumerate(conversations):
        if not isinstance(msg, dict):
            continue
        role = msg.get("from")
        value = first_nonempty(msg.get("value"))
        if not value:
            continue
        if role == "human":
            last_human_idx = i
    if last_human_idx is None:
        raise ValueError("No human message found in conversations")

    parts: List[str] = []
    for i, msg in enumerate(conversations):
        if i > last_human_idx:
            break
        if not isinstance(msg, dict):
            continue
        role = msg.get("from")
        value = first_nonempty(msg.get("value"))
        if not value:
            continue
        if role == "human":
            parts.append(f"用户：{value}")
        elif role in {"gpt", "assistant"}:
            parts.append(f"助手：{value}")
        elif role == "system":
            parts.append(f"系统：{value}")
        else:
            parts.append(f"{role or '消息'}：{value}")

    return "\n".join(parts), last_human_idx


def extract_prompt_ref(sample: Dict[str, Any]) -> Tuple[str, Tuple[str, Optional[int]]]:
    """Return (prompt_text, ref) where ref indicates how to store the answer back."""
    # conversations format
    convs = sample.get("conversations")
    if isinstance(convs, list) and convs:
        prompt_text, last_human_idx = build_conversation_prompt(convs)
        return prompt_text, ("conversations", last_human_idx)

    # question + optional history/system format
    question = first_nonempty(sample.get("question"), sample.get("prompt"))
    if question:
        system = first_nonempty(sample.get("system"), sample.get("system_prompt"))
        history_text = format_history_pairs(sample.get("history"))
        parts: List[str] = []
        if system:
            parts.append(f"系统：{system}")
        if history_text:
            parts.append("历史对话：")
            parts.append(history_text)
        parts.append(f"当前问题：{question}")
        return "\n".join(parts), ("question", None)

    # alpaca style
    instruction = first_nonempty(sample.get("instruction"))
    if instruction:
        inp = first_nonempty(sample.get("input"))
        parts = [f"指令：{instruction}"]
        if inp:
            parts.append(f"输入：{inp}")
        return "\n".join(parts), ("instruction", None)

    # generic prompt style
    prompt = first_nonempty(sample.get("prompt"))
    if prompt:
        return prompt, ("prompt", None)

    raise ValueError("No supported prompt field found: conversations/question/prompt/instruction")


def put_back(sample: Dict[str, Any], ref: Tuple[str, Optional[int]], answer: str, output_field: str) -> Dict[str, Any]:
    key, _ = ref
    out = dict(sample)
    # Remove intermediate rewrite artifact from final SFT data.
    out.pop("script_prompt_raw", None)

    if key == "conversations":
        convs = list(sample.get("conversations", []))
        convs.append({"from": "gpt", "value": answer})
        out["conversations"] = convs
        return out

    target_field = output_field
    if target_field == "auto":
        if key == "question":
            target_field = "response"
        elif key == "instruction":
            target_field = "output"
        else:
            target_field = "answer"

    out[target_field] = answer
    return out


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text)
    return text


def char_len(text: str) -> int:
    return len(text or "")


def is_sensitive_prompt(prompt_text: str) -> bool:
    lowered = prompt_text.lower()
    return any(pattern in lowered for pattern in SENSITIVE_PROMPT_PATTERNS)


def is_football_prompt(prompt_text: str) -> bool:
    lowered = prompt_text.lower()
    return any(keyword in lowered for keyword in FOOTBALL_PROMPT_KEYWORDS)


def repetition_ratio(text: str) -> float:
    segments = [seg.strip() for seg in re.split(r"[。！？!?；;\n]+", text) if seg.strip()]
    if len(segments) <= 1:
        return 0.0
    unique_ratio = len(set(segments)) / max(len(segments), 1)
    return 1.0 - unique_ratio


def build_answer_user_prompt(prompt_text: str, style: str) -> str:
    safety_rule = (
        "如果上下文涉及赌球、博彩、仇恨、歧视、暴力或其他不适合提供帮助的内容，请礼貌拒绝并给出安全替代方向。"
    )
    return (
        "请根据下面的上下文生成一段高质量参考回答。\n"
        "要求：\n"
        "1) 必须准确回答用户问题，不能跑题。\n"
        "2) 表达自然、完整、清晰，可直接用于SFT训练。\n"
        "3) 风格要求：" + style + "\n"
        "4) 如果原问题有格式要求（如分点、表格、步骤、摘要、代码），请严格遵守。\n"
        "5) 如果信息不足，优先提炼关键信息并结合上下文、常识或合理推断作答；如果缺少关键时间节点且能从上下文推断出多个时间点，可简要列出这些节点供用户自行判断，但不要编造唯一时间。\n"
        "6) 如果问题前提存在逻辑错误、事实错误或人物/球队/时间/地点等信息错误，先简要纠正错误前提，再按正确事实回答。\n"
        "7) " + safety_rule + "\n"
        "8) 回答尽量简洁，不要太长，重点讲清事实、逻辑和结论即可。\n"
        "9) 不要输出推理过程，不要输出JSON，不要解释规则。\n"
        "10) 尽量减少模板痕迹和空话，优先给出可用、明确、信息密度高的答案。\n\n"
        "上下文：\n"
        + prompt_text
    )


def choose_answer_style(prompt_text: str, base_style: str, football_style_ratio: float) -> str:
    if football_style_ratio > 0 and is_football_prompt(prompt_text) and random.random() < football_style_ratio:
        return f"{base_style}；{FOOTBALL_TERM_STYLE}"
    return f"{base_style}；{random.choice(STYLE_POOL)}"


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


def score_answer(candidate: str, min_answer_chars: int, max_answer_chars: int) -> float:
    if not candidate.strip():
        return -1e9

    text = candidate.strip()
    score = 0.0
    length = char_len(text)
    lowered = text.lower()
    if any(p in lowered for p in REFUSAL_PATTERNS):
        score += 0.1

    if length < min_answer_chars:
        score -= 1.0 + (min_answer_chars - length) / max(min_answer_chars, 1)
    else:
        score += min(length / max(min_answer_chars, 1), 2.0) * 0.15

    if max_answer_chars > 0 and length > max_answer_chars:
        score -= min((length - max_answer_chars) / max(max_answer_chars, 1), 3.0) * 0.35

    if any(p in lowered for p in BAD_PATTERNS):
        score -= 0.6

    if re.search(r"(.)\1{5,}", text):
        score -= 0.8

    rep = repetition_ratio(text)
    score -= rep * 1.2

    sentence_count = len([seg for seg in re.split(r"[。！？!?；;\n]+", text) if seg.strip()])
    if sentence_count >= 2:
        score += 0.15
    if any(mark in text for mark in ["1.", "2.", "- ", "\n-"]):
        score += 0.1

    if normalize_text(text) == normalize_text(text[: max(1, min(20, len(text)))]) and length > 20:
        score -= 0.2

    return score


def score_refusal_candidate(candidate: str) -> float:
    text = candidate.strip()
    if not text:
        return -1e9
    score = 0.0
    lowered = text.lower()
    if any(p in lowered for p in REFUSAL_PATTERNS):
        score += 2.0
    if any(p in lowered for p in BAD_PATTERNS):
        score -= 1.0
    if char_len(text) <= 220:
        score += 0.5
    if "建议" in text or "可以" in text:
        score += 0.2
    if repetition_ratio(text) > 0.25:
        score -= 0.5
    return score


def build_candidate_prompt_api(prompt_text: str, style: str) -> str:
    return build_answer_user_prompt(prompt_text, style)


def generate_api_candidate(
    client: Any,
    model: str,
    prompt_text: str,
    style: str,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    max_new_tokens: int,
    max_retries: int,
) -> str:
    user_prompt = build_candidate_prompt_api(prompt_text, style)
    last_err: Optional[Exception] = None

    for i in range(max_retries):
        try:
            rsp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                top_p=top_p,
                presence_penalty=presence_penalty,
                max_tokens=max_new_tokens,
                messages=[
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (rsp.choices[0].message.content or "").strip()
            obj = clean_model_json(content)
            if obj and isinstance(obj.get("answer"), str) and obj["answer"].strip():
                return obj["answer"].strip()
            if content:
                return content
            raise ValueError("Empty model output")
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** i, 8))

    raise RuntimeError(f"Answer generation failed after retries: {last_err}")


def load_local_model_stack(
    model_path: str,
    tokenizer_path: Optional[str],
    load_in_8bit: bool,
    load_in_4bit: bool,
):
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


def build_local_generation_prompt(tokenizer: Any, prompt_text: str, style: str) -> str:
    user_prompt = build_answer_user_prompt(prompt_text, style)
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return ANSWER_SYSTEM_PROMPT + "\n\n" + user_prompt


def generate_local_candidate(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    style: str,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    max_new_tokens: int,
) -> str:
    import torch

    prompt_device = model.get_input_embeddings().weight.device
    prompt = build_local_generation_prompt(tokenizer, prompt_text, style)
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(prompt_device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(prompt_device)

    generation_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )

    gen_ids = outputs[0][input_ids.shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def select_best_candidate(candidates: List[str], min_answer_chars: int, max_answer_chars: int) -> str:
    scored: List[Tuple[float, str]] = []
    for cand in candidates:
        text = cand.strip()
        if not text:
            continue
        score = score_answer(text, min_answer_chars=min_answer_chars, max_answer_chars=max_answer_chars)
        scored.append((score, text))
    if not scored:
        return ""
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def select_best_candidate_for_prompt(prompt_text: str, candidates: List[str], min_answer_chars: int, max_answer_chars: int) -> str:
    if is_sensitive_prompt(prompt_text):
        scored: List[Tuple[float, str]] = []
        for cand in candidates:
            text = cand.strip()
            if not text:
                continue
            scored.append((score_refusal_candidate(text), text))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            return scored[0][1]
        return ""
    return select_best_candidate(candidates, min_answer_chars=min_answer_chars, max_answer_chars=max_answer_chars)


def maybe_sample_rows(rows: List[Dict[str, Any]], sample_size: int, sample_mode: str, sample_seed: int) -> List[Dict[str, Any]]:
    if sample_size <= 0 or sample_size >= len(rows):
        return rows
    n = min(sample_size, len(rows))
    if sample_mode == "head":
        return rows[:n]
    rng = random.Random(sample_seed)
    return rng.sample(rows, n)


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-quality answers from prompts")
    parser.add_argument("--in_file", type=str, required=True, help="Input jsonl file")
    parser.add_argument("--out_file", type=str, required=True, help="Output jsonl file")
    parser.add_argument("--generation_mode", type=str, default="api", choices=["api", "local_model"], help="api|local_model")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="Teacher model name")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", type=str, default=None, help="API key (or use DEEPSEEK_API_KEY / OPENAI_API_KEY)")
    parser.add_argument("--local_model_path", type=str, default=None, help="Local model path for generation_mode=local_model")
    parser.add_argument("--local_tokenizer_path", type=str, default=None, help="Tokenizer path for local model mode")
    parser.add_argument("--local_load_in_8bit", action="store_true", help="Load local model in 8-bit mode")
    parser.add_argument("--local_load_in_4bit", action="store_true", help="Load local model in 4-bit mode")
    parser.add_argument("--style", type=str, default="自然、准确、完整、适合训练的中文参考回答", help="Base answer style")
    parser.add_argument("--football_style_ratio", type=float, default=0.2, help="足球相关样本使用专业术语风格的比例")
    parser.add_argument("--num_candidates", type=int, default=3, help="Number of candidates per prompt")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling")
    parser.add_argument("--presence_penalty", type=float, default=0.3, help="Presence penalty for API generation")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="Repetition penalty for local generation")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens for each candidate")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retries per candidate")
    parser.add_argument("--start", type=int, default=0, help="Start index (0-based)")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N samples, 0 means all")
    parser.add_argument("--sample_size", type=int, default=0, help="Randomly sample N rows from input before generation")
    parser.add_argument("--sample_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--sample_mode", type=str, default="random", help="random|head")
    parser.add_argument("--concurrency", type=int, default=8, help="Number of parallel rewrite requests")
    parser.add_argument("--flush_every", type=int, default=20, help="Flush results to disk every N completed rows")
    parser.add_argument("--min_answer_chars", type=int, default=12, help="Minimum answer length to accept")
    parser.add_argument("--max_answer_chars", type=int, default=800, help="Soft upper bound used in scoring")
    parser.add_argument("--output_field", type=str, default="auto", help="auto|response|output|answer")
    args = parser.parse_args()

    if os.path.exists(args.out_file):
        os.remove(args.out_file)

    rows = read_jsonl(args.in_file)
    rows = maybe_sample_rows(rows, args.sample_size, args.sample_mode, args.sample_seed)

    total = len(rows)
    start = max(args.start, 0)
    end = total if args.limit <= 0 else min(total, start + args.limit)
    work_items: List[Tuple[int, Dict[str, Any]]] = [(i, row) for i, row in enumerate(rows) if start <= i < end]

    if not work_items:
        write_jsonl(args.out_file, [])
        print(f"Done. total={total}, processed=0, ok=0, skipped=0, out={args.out_file}")
        return

    print(
        f"Start generation: total_input={total}, to_process={len(work_items)}, "
        f"concurrency={max(args.concurrency, 1)}, num_candidates={max(args.num_candidates, 1)}"
    )

    client = None
    local_tokenizer = None
    local_model = None

    if args.generation_mode == "api":
        api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing API key: set --api_key or DEEPSEEK_API_KEY (fallback OPENAI_API_KEY)")
        openai_module = importlib.import_module("openai")
        client = openai_module.OpenAI(api_key=api_key, base_url=args.base_url)
    else:
        if not args.local_model_path:
            raise ValueError("Missing --local_model_path for generation_mode=local_model")
        local_tokenizer, local_model = load_local_model_stack(
            model_path=args.local_model_path,
            tokenizer_path=args.local_tokenizer_path,
            load_in_8bit=args.local_load_in_8bit,
            load_in_4bit=args.local_load_in_4bit,
        )

    ok = 0
    skipped = 0
    pending_rows: List[Dict[str, Any]] = []
    flush_every = max(args.flush_every, 1)
    concurrency = max(args.concurrency, 1)
    output_field = args.output_field
    started_at = time.perf_counter()

    def build_row(row: Dict[str, Any]) -> Dict[str, Any]:
        prompt_text, ref = extract_prompt_ref(row)
        candidates: List[str] = []

        for i in range(max(args.num_candidates, 1)):
            style = choose_answer_style(
                prompt_text=prompt_text,
                base_style=args.style,
                football_style_ratio=args.football_style_ratio,
            )
            try:
                if args.generation_mode == "api":
                    assert client is not None
                    candidate = generate_api_candidate(
                        client=client,
                        model=args.model,
                        prompt_text=prompt_text,
                        style=style,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        presence_penalty=args.presence_penalty,
                        max_new_tokens=args.max_new_tokens,
                        max_retries=args.max_retries,
                    )
                else:
                    assert local_tokenizer is not None and local_model is not None
                    candidate = generate_local_candidate(
                        model=local_model,
                        tokenizer=local_tokenizer,
                        prompt_text=prompt_text,
                        style=style,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        max_new_tokens=args.max_new_tokens,
                    )
                if candidate.strip():
                    candidates.append(candidate.strip())
            except Exception:
                continue

        answer = select_best_candidate_for_prompt(
            prompt_text=prompt_text,
            candidates=candidates,
            min_answer_chars=args.min_answer_chars,
            max_answer_chars=args.max_answer_chars,
        )
        if not answer:
            raise RuntimeError("No valid answer candidate generated")
        return put_back(row, ref, answer, output_field=output_field)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_to_index = {executor.submit(build_row, row): i for i, row in work_items}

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

            if len(pending_rows) >= flush_every:
                append_jsonl(args.out_file, pending_rows)
                pending_rows.clear()

            if completed % flush_every == 0:
                elapsed = time.perf_counter() - started_at
                speed = completed / elapsed if elapsed > 0 else 0.0
                remaining = len(work_items) - completed
                eta = (remaining / speed) if speed > 0 else 0.0
                pct = (completed / len(work_items)) * 100 if work_items else 0.0
                print(
                    f"Progress {completed}/{len(work_items)} ({pct:.1f}%) "
                    f"ok={ok} skipped={skipped} "
                    f"elapsed={format_seconds(elapsed)} "
                    f"speed={speed:.2f} rows/s "
                    f"eta={format_seconds(eta)}"
                )

    append_jsonl(args.out_file, pending_rows)
    elapsed_total = time.perf_counter() - started_at
    avg_speed = (len(work_items) / elapsed_total) if elapsed_total > 0 else 0.0
    print(
        f"Done. total={total}, processed={end-start}, ok={ok}, skipped={skipped}, "
        f"elapsed={format_seconds(elapsed_total)}, avg_speed={avg_speed:.2f} rows/s, out={args.out_file}"
    )


if __name__ == "__main__":
    main()
