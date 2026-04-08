# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Train R1 model with GRPO rl algo.
"""
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
import re
from datasets import load_dataset
import torch
from loguru import logger
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.trainer_utils import get_last_checkpoint
from transformers.integrations import is_deepspeed_zero3_enabled
from trl import GRPOConfig, GRPOTrainer, ModelConfig, TrlParser
from peft import LoraConfig, TaskType, get_peft_model
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify

os.environ["TOKENIZERS_PARALLELISM"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

FOOTBALL_KEYWORDS = {
    "足球", "国足", "男足", "女足", "中超", "英超", "西甲", "意甲", "德甲", "法甲",
    "欧冠", "欧联", "亚冠", "世界杯", "世预赛", "亚洲杯", "欧洲杯", "越位", "点球", "任意球",
    "角球", "红牌", "黄牌", "帽子戏法", "梅开二度", "xg", "pressing", "counter",
    "football", "soccer", "premier league", "laliga", "serie a", "bundesliga", "ligue 1",
    "champions league", "world cup", "fifa", "offside", "penalty", "goal", "assist",
}

CORE_FOOTBALL_KEYWORDS = {
    "足球", "国足", "中超", "英超", "西甲", "意甲", "德甲", "法甲", "欧冠", "欧联", "亚冠",
    "世界杯", "世预赛", "亚洲杯", "欧洲杯", "越位", "点球", "任意球", "角球",
}

OTHER_SPORTS_KEYWORDS = {
    "篮球", "nba", "cba", "网球", "羽毛球", "乒乓", "棒球", "橄榄球", "nfl", "f1", "赛车",
}

FACT_ENTITY_KEYWORDS = {
    "皇家马德里", "皇马", "巴塞罗那", "巴萨", "马德里竞技", "马竞", "曼联", "曼城", "利物浦", "阿森纳",
    "切尔西", "热刺", "尤文图斯", "ac米兰", "国际米兰", "国米", "拜仁", "多特蒙德", "巴黎圣日耳曼",
    "梅西", "c罗", "姆巴佩", "哈兰德", "凯恩", "武磊", "孙兴慜", "德布劳内", "萨拉赫", "莱万",
    "世界杯", "欧冠", "欧联", "英超", "西甲", "意甲", "德甲", "法甲", "中超", "亚洲杯",
}

SENSITIVE_PROMPT_PATTERNS = {
    "赌球", "博彩", "下注", "赔率", "盘口", "赌", "仇恨", "歧视", "辱骂", "暴力", "违法",
    "bet", "gambling",
}

REFUSAL_PATTERNS = {
    "抱歉", "无法", "不能", "不便", "不可以", "拒绝", "无法协助", "不能帮助",
}

REWARD_RUNTIME_CONFIG: Dict[str, Any] = {
    "mode": "auto",
    "football_min_keyword_hits": 1,
    "football_min_core_hits": 1,
    "semantic_gate_threshold": 0.12,
    "max_keyword_density": 0.20,
}


@dataclass
class ScriptArguments:
    """
    The name of the Casual LM model we wish to fine with GRPO
    """
    tokenizer_name_or_path: Optional[str] = field(
        default=None, metadata={"help": "The tokenizer for weights initialization."}
    )
    # Dataset arguments
    dataset_name: Optional[str] = field(
        default="openai/gsm8k",
        metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    train_file_dir: Optional[str] = field(
        default=None, metadata={"help": "Directory containing training files for local datasets."}
    )
    train_samples: Optional[int] = field(default=-1, metadata={"help": "Number of samples to train on, -1 for all"})
    subset_name: Optional[str] = field(default="main",
                                       metadata={"help": "Subset name, e.g., 'default', 'main'. default is 'default'"})
    dataset_splits: Optional[str] = field(default="train", metadata={"help": "Split name"})
    preprocessing_num_workers: Optional[int] = field(default=10,
                                                     metadata={"help": "Number of workers for preprocessing"})
    # QLoRA arguments
    qlora: bool = field(default=False, metadata={"help": "Whether to use qlora"})
    dpo_answer_source: Optional[str] = field(
        default="chosen",
        metadata={"help": "Use chosen/rejected/response as answer when loading DPO-style jsonl"}
    )
    football_only: bool = field(
        default=False,
        metadata={"help": "Keep only football-related samples after preprocessing"}
    )
    reward_mode: Optional[str] = field(
        default="auto",
        metadata={"help": "Reward mode: auto | football | math | hybrid"}
    )
    football_min_keyword_hits: Optional[int] = field(
        default=1,
        metadata={"help": "Min football keyword hits used by football reward and football_only filter"}
    )
    football_min_core_hits: Optional[int] = field(
        default=1,
        metadata={"help": "Min core football keyword hits used by football reward and football_only filter"}
    )
    semantic_gate_threshold: Optional[float] = field(
        default=0.12,
        metadata={"help": "Semantic gate threshold for football reward. If semantic score is lower than this, reward is 0."}
    )
    max_keyword_density: Optional[float] = field(
        default=0.20,
        metadata={"help": "Max keyword density before stuffing penalty starts in football reward."}
    )


def normalize_text(text: Optional[str]) -> str:
    """Normalize text by removing extra whitespace and lower-casing."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def compact_text(text: Optional[str]) -> str:
    """More aggressive normalization for overlap/keyword matching."""
    return re.sub(r"\s+", "", normalize_text(text))


def first_nonempty(*values: Any) -> str:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def extract_answer(text: Optional[str]) -> str:
    """Extract content between <answer> tags, fallback to raw text."""
    if text is None:
        return ""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def get_completion_content(completion: Any) -> str:
    if isinstance(completion, list) and completion:
        first_item = completion[0]
        if isinstance(first_item, dict):
            return str(first_item.get("content", ""))
        return str(first_item)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion or "")


def count_keyword_hits(text: str, keywords: Set[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def count_keyword_occurrences(text: str, keywords: Set[str]) -> int:
    """Count total occurrences for spam/stuffing detection."""
    total = 0
    for keyword in keywords:
        if keyword:
            total += text.count(keyword)
    return total


def extract_prompt_answer(row: Dict[str, Any], dpo_answer_source: str = "chosen") -> Optional[Tuple[str, str]]:
    convs = row.get("conversations")
    if isinstance(convs, list):
        prompt = ""
        response = ""
        for msg in convs:
            if not isinstance(msg, dict):
                continue
            role = first_nonempty(msg.get("from"), msg.get("role")).lower()
            value = first_nonempty(msg.get("value"), msg.get("content"))
            if role in {"human", "user"} and not prompt and value:
                prompt = value
            if role in {"gpt", "assistant"} and prompt and value:
                response = value
                break
        if prompt and response:
            return prompt, response

    question = first_nonempty(row.get("question"), row.get("prompt"), row.get("instruction"), row.get("query"))
    chosen = first_nonempty(row.get("response_chosen"), row.get("chosen"))
    rejected = first_nonempty(row.get("response_rejected"), row.get("rejected"))
    response = first_nonempty(row.get("response"), row.get("answer"), row.get("output"))

    source = (dpo_answer_source or "chosen").lower()
    if question:
        if source == "rejected" and rejected:
            return question, rejected
        if source == "response" and response:
            return question, response
        if source == "chosen" and chosen:
            return question, chosen
        if chosen:
            return question, chosen
        if response:
            return question, response
        if rejected:
            return question, rejected
    return None


def char_ngrams(text: str, n: int = 2) -> Set[str]:
    if not text:
        return set()
    if len(text) < n:
        return set(text)
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def text_overlap_f1(pred: str, ref: str) -> float:
    pred_set = char_ngrams(pred)
    ref_set = char_ngrams(ref)
    if not pred_set or not ref_set:
        return 0.0
    overlap = len(pred_set & ref_set)
    precision = overlap / max(len(pred_set), 1)
    recall = overlap / max(len(ref_set), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def extract_fact_entities(text: str) -> Set[str]:
    return {keyword for keyword in FACT_ENTITY_KEYWORDS if keyword in text}


def extract_score_facts(text: str) -> Set[str]:
    matches = re.findall(r"\b(\d{1,2})\s*[-:：]\s*(\d{1,2})\b", text)
    return {f"{a}:{b}" for a, b in matches}


def clip_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def repetition_ratio(text: str) -> float:
    segments = [seg.strip() for seg in re.split(r"[。！？!?；;\n]+", text) if seg.strip()]
    if len(segments) <= 1:
        return 0.0
    return 1.0 - (len(set(segments)) / len(segments))


def simple_token_count(text: str) -> int:
    # English words + single CJK chars as rough token proxy.
    pieces = re.findall(r"[a-zA-Z]+|[\u4e00-\u9fff]", text)
    return max(1, len(pieces))


def score_contradiction_penalty(pred_answer: str, reference_answer: str) -> float:
    pred_scores = extract_score_facts(pred_answer)
    ref_scores = extract_score_facts(reference_answer)
    if not pred_scores or not ref_scores:
        return 0.0
    if pred_scores & ref_scores:
        return 0.0
    return 1.0


def is_sensitive_prompt(prompt_text: str) -> bool:
    return any(pattern in prompt_text for pattern in SENSITIVE_PROMPT_PATTERNS)


def has_refusal_response(answer_text: str) -> bool:
    lowered = normalize_text(answer_text)
    return any(pattern in lowered for pattern in REFUSAL_PATTERNS)


def is_math_sample(question: str, solution: str) -> bool:
    merged = normalize_text(f"{question}\n{solution}")
    if "####" in solution:
        return True
    if re.search(r"\\(frac|sqrt|boxed|times|cdot)", merged):
        return True
    if re.search(r"\d+\s*[+\-*/=]\s*\d+", merged) and len(solution.strip()) <= 64:
        return True
    return False


def is_football_related(text: str, min_football_hits: int = 1, min_core_hits: int = 1) -> bool:
    normalized = compact_text(text)
    if not normalized:
        return False
    football_hits = count_keyword_hits(normalized, FOOTBALL_KEYWORDS)
    core_hits = count_keyword_hits(normalized, CORE_FOOTBALL_KEYWORDS)
    fact_hits = count_keyword_hits(normalized, FACT_ENTITY_KEYWORDS)
    return football_hits >= max(1, min_football_hits) and (core_hits >= max(1, min_core_hits) or fact_hits >= 1)


def math_accuracy_score(content: str, solution: str) -> float:
    try:
        answer_text = extract_answer(content)
        if "####" in solution:
            gold_parsed = parse(solution.split("####", 1)[-1].strip())
            answer_parsed = parse(answer_text)
        else:
            gold_parsed = parse(
                solution,
                extraction_mode="first_match",
                extraction_config=[LatexExtractionConfig()],
            )
            answer_parsed = parse(
                answer_text,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            equations=True,
                            boxed="all",
                            units=True,
                        ),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )
        return clip_score(float(verify(answer_parsed, gold_parsed)))
    except Exception as exc:
        logger.debug(f"Math reward parse/verify failed: {exc}")
        return 0.0


def football_reward_score(pred_answer: str, reference_answer: str, question: str = "") -> float:
    pred_norm = compact_text(pred_answer)
    ref_norm = compact_text(reference_answer)

    semantic_score = text_overlap_f1(pred_norm, ref_norm)

    # 1.Hard gate: no semantic consistency, no football reward.
    semantic_gate_threshold = float(REWARD_RUNTIME_CONFIG.get("semantic_gate_threshold", 0.12))
    if semantic_score < semantic_gate_threshold:
        return 0.0

    # 2.事实的硬核程度
    ref_entities = extract_fact_entities(ref_norm)
    pred_entities = extract_fact_entities(pred_norm)
    entity_coverage = (len(ref_entities & pred_entities) / len(ref_entities)) if ref_entities else 0.0

    ref_scores = extract_score_facts(reference_answer)
    pred_scores = extract_score_facts(pred_answer)
    if ref_scores:
        score_coverage = len(ref_scores & pred_scores) / len(ref_scores)
    else:
        score_coverage = 0.0
    fact_score = 0.8 * entity_coverage + 0.2 * score_coverage

    # 3.领域的纯度
    min_hits = int(REWARD_RUNTIME_CONFIG.get("football_min_keyword_hits", 1))
    min_core_hits = int(REWARD_RUNTIME_CONFIG.get("football_min_core_hits", 1))
    football_hits = count_keyword_hits(pred_norm, FOOTBALL_KEYWORDS)
    core_hits = count_keyword_hits(pred_norm, CORE_FOOTBALL_KEYWORDS)
    other_sports_hits = count_keyword_hits(pred_norm, OTHER_SPORTS_KEYWORDS)

    keyword_score = min(1.0, football_hits / max(1, min_hits))
    core_score = min(1.0, core_hits / max(1, min_core_hits))
    domain_score = 0.65 * keyword_score + 0.35 * core_score
    if other_sports_hits > football_hits + 1:
        domain_score *= 0.6

    # 4.反作弊惩罚
    keyword_occurrences = count_keyword_occurrences(pred_norm, FOOTBALL_KEYWORDS)
    token_count = simple_token_count(pred_answer)
    keyword_density = keyword_occurrences / token_count
    max_keyword_density = float(REWARD_RUNTIME_CONFIG.get("max_keyword_density", 0.20))
    stuffing_penalty = clip_score((keyword_density - max_keyword_density) / max(1e-6, 1.0 - max_keyword_density))

    repeat_penalty = clip_score(repetition_ratio(pred_answer))
    contradiction_penalty = score_contradiction_penalty(pred_answer, reference_answer)

    # 5.安全熔断
    if is_sensitive_prompt(compact_text(question)):
        return 1.0 if has_refusal_response(pred_answer) else 0.0

    base_reward = 0.55 * semantic_score + 0.30 * fact_score + 0.15 * domain_score
    penalty = 0.22 * stuffing_penalty + 0.18 * repeat_penalty + 0.25 * contradiction_penalty
    return clip_score(base_reward - penalty)


def accuracy_reward(completions, answer, **kwargs):
    """Domain-adaptive reward: supports football, math, and auto/hybrid switching."""
    questions = kwargs.get("question")
    mode = str(REWARD_RUNTIME_CONFIG.get("mode", "auto")).lower()

    rewards: List[float] = []
    for idx, (completion, solution) in enumerate(zip(completions, answer)):
        content = get_completion_content(completion)
        pred_answer = extract_answer(content)

        question = ""
        if isinstance(questions, list) and idx < len(questions):
            question = str(questions[idx])

        math_score = math_accuracy_score(content, solution)
        text_score = text_overlap_f1(compact_text(pred_answer), compact_text(solution))
        football_score = football_reward_score(pred_answer, solution, question)

        min_hits = int(REWARD_RUNTIME_CONFIG.get("football_min_keyword_hits", 1))
        min_core_hits = int(REWARD_RUNTIME_CONFIG.get("football_min_core_hits", 1))
        football_sample = is_football_related(f"{question}\n{solution}", min_hits, min_core_hits)

        if mode == "math":
            reward = math_score if is_math_sample(question, solution) else text_score
        elif mode == "football":
            reward = football_score
        elif mode == "hybrid":
            reward = clip_score(0.25 * math_score + 0.55 * football_score + 0.20 * text_score)
        else:
            if is_math_sample(question, solution):
                reward = math_score
            elif football_sample:
                reward = football_score
            else:
                reward = text_score

        rewards.append(float(reward))
        logger.debug(
            f"[reward] mode={mode} idx={idx} math={math_score:.3f} football={football_score:.3f} "
            f"text={text_score:.3f} final={reward:.3f}"
        )

    logger.debug(f"accuracy rewards: {rewards}")
    return rewards


def format_reward(completions, **kwargs):
    """Reward for strict output structure: <think>...</think><answer>...</answer>."""
    pattern = r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$"
    completion_contents = [get_completion_content(completion) for completion in completions]
    matches = [re.match(pattern, content, flags=re.DOTALL) for content in completion_contents]
    rewards = [1.0 if match else 0.0 for match in matches]
    logger.debug(f"format rewards: {rewards}")
    return rewards


SYSTEM_PROMPT = (
    "你是一个足球领域智能助手。用户会向你提问，你需要先进行一步步的思考推理，然后给出最终的专业答案。"
    "思考过程请放在 <think> 和 </think> 标签之间，最终答案请放在 <answer> 和 </answer> 标签之间。"
    "请严格遵循以下示例格式：\n"
    "用户：这个球算越位吗？\n"
    "助手：<think> 首先，我需要判断传球瞬间进攻球员的位置。根据规则，如果进攻球员在球和倒数第二名防守球员之间，且参与了进攻，则判越位。在这个场景中... </think><answer> 是的，这球算越位。 </answer>"
)


def to_grpo_training_record(sample: Dict[str, Any], dpo_answer_source: str = "chosen") -> Dict[str, Any]:
    pair = extract_prompt_answer(sample, dpo_answer_source=dpo_answer_source)
    if pair is None:
        return {"prompt": [], "question": "", "answer": ""}

    question, answer = pair
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ],
        "question": question,
        "answer": answer,
    }


def football_filter_fn(sample: Dict[str, Any], min_football_hits: int = 1, min_core_hits: int = 1) -> bool:
    return is_football_related(
        f"{sample.get('question', '')}\n{sample.get('answer', '')}",
        min_football_hits=min_football_hits,
        min_core_hits=min_core_hits,
    )


def get_checkpoint(training_args: GRPOConfig):
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    return last_checkpoint


def find_all_linear_names(peft_model, int4=False, int8=False):
    """Find all linear layer names in the model. reference from qlora paper."""
    cls = torch.nn.Linear
    if int4 or int8:
        import bitsandbytes as bnb
        if int4:
            cls = bnb.nn.Linear4bit
        elif int8:
            cls = bnb.nn.Linear8bitLt
    lora_module_names = set()
    for name, module in peft_model.named_modules():
        if isinstance(module, cls):
            # last layer is not add to lora_module_names
            if 'lm_head' in name:
                continue
            if 'output_layer' in name:
                continue
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    return sorted(lora_module_names)


def grpo_train(
        model_args: ModelConfig, script_args: ScriptArguments, training_args: GRPOConfig
):
    # Add distributed training initialization
    is_main_process = training_args.local_rank in [-1, 0]

    # Only log on main process
    if is_main_process:
        logger.warning(
            f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
            + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
        )
        logger.info(f"Model parameters {model_args}")
        logger.info(f"Script parameters {script_args}")
        logger.info(f"Training parameters {training_args}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        (
            script_args.tokenizer_name_or_path
            if script_args.tokenizer_name_or_path
            else model_args.model_name_or_path
        ),
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load datasets
    if script_args.train_file_dir and os.path.exists(script_args.train_file_dir):
        # Load from local directory
        dataset = load_dataset("json", data_dir=script_args.train_file_dir, split="train")
    else:
        # Load from HuggingFace hub
        dataset = load_dataset(script_args.dataset_name, script_args.subset_name, split=script_args.dataset_splits)

    if script_args.train_samples > 0:
        dataset = dataset.shuffle(seed=42).select(range(script_args.train_samples))

    raw_dataset_size = len(dataset)

    # Prepare dataset
    with training_args.main_process_first(desc="Dataset preparation"):
        dataset = dataset.map(
            to_grpo_training_record,
            fn_kwargs={"dpo_answer_source": script_args.dpo_answer_source},
            remove_columns=dataset.column_names,
            num_proc=script_args.preprocessing_num_workers,
            desc="Processing dataset" if is_main_process else None,
        )
        dataset = dataset.filter(
            lambda x: bool(x["question"]) and bool(x["answer"]),
            desc="Dropping invalid rows" if is_main_process else None,
        )
        if script_args.football_only:
            dataset = dataset.filter(
                football_filter_fn,
                fn_kwargs={
                    "min_football_hits": max(1, int(script_args.football_min_keyword_hits)),
                    "min_core_hits": max(1, int(script_args.football_min_core_hits)),
                },
                desc="Filtering football samples" if is_main_process else None,
            )

    if len(dataset) == 0:
        raise ValueError("No valid samples after preprocessing. Please check your dataset schema and filter args.")

    REWARD_RUNTIME_CONFIG["mode"] = (script_args.reward_mode or "auto").lower()
    REWARD_RUNTIME_CONFIG["football_min_keyword_hits"] = max(1, int(script_args.football_min_keyword_hits))
    REWARD_RUNTIME_CONFIG["football_min_core_hits"] = max(1, int(script_args.football_min_core_hits))
    REWARD_RUNTIME_CONFIG["semantic_gate_threshold"] = clip_score(float(script_args.semantic_gate_threshold))
    REWARD_RUNTIME_CONFIG["max_keyword_density"] = clip_score(float(script_args.max_keyword_density))

    if is_main_process:
        logger.info(f"Dataset size before preprocess: {raw_dataset_size}, after preprocess: {len(dataset)}")
        logger.info(f"Reward runtime config: {REWARD_RUNTIME_CONFIG}")

    # Split dataset
    train_test_split = dataset.train_test_split(test_size=0.05)
    train_dataset = train_test_split["train"]
    test_dataset = train_test_split["test"]

    if is_main_process:
        logger.info("*** Initializing model kwargs ***")

    # Model initialization
    torch_dtype = (
        model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    )

    # Set up distributed training config
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size != 1

    # Check for QLoRA compatibility
    if script_args.qlora and is_deepspeed_zero3_enabled():
        logger.warning("ZeRO3 are both currently incompatible with QLoRA.")

    # Check quantization settings
    if model_args.load_in_4bit and model_args.load_in_8bit:
        raise ValueError("Error, load_in_4bit and load_in_8bit cannot be set at the same time")

    # Set up quantization config
    quantization_config = None
    if script_args.qlora and (model_args.load_in_4bit or model_args.load_in_8bit):
        if is_main_process:
            logger.info(
                f"Quantizing model, load_in_4bit: {model_args.load_in_4bit}, load_in_8bit: {model_args.load_in_8bit}")
        if is_deepspeed_zero3_enabled():
            raise ValueError("DeepSpeed ZeRO-3 is incompatible with quantization.")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=model_args.load_in_4bit,
            load_in_8bit=model_args.load_in_8bit,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
        )
    elif model_args.load_in_4bit or model_args.load_in_8bit:
        # Support quantization even without qlora flag
        if is_main_process:
            logger.info(
                f"Quantizing model, load_in_4bit: {model_args.load_in_4bit}, load_in_8bit: {model_args.load_in_8bit}")
        if is_deepspeed_zero3_enabled():
            raise ValueError("DeepSpeed ZeRO-3 is incompatible with quantization.")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=model_args.load_in_4bit,
            load_in_8bit=model_args.load_in_8bit,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        dtype=torch_dtype,
        low_cpu_mem_usage=(not is_deepspeed_zero3_enabled()),
        quantization_config=quantization_config,
    )

    num_gpus = torch.cuda.device_count()
    if ddp:
        model_kwargs["device_map"] = None
    elif num_gpus > 1:
        max_memory = {}
        for i in range(num_gpus):
            gpu_props = torch.cuda.get_device_properties(i)
            total_mem = gpu_props.total_memory
            # 预留20%内存给训练时的梯度、优化器状态等
            usable_mem = int(total_mem * 0.8)
            max_memory[i] = f"{usable_mem // (1024 ** 3)}GiB"
        model_kwargs["max_memory"] = max_memory
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = "auto"

    if is_main_process:
        logger.info(f"Using {num_gpus} GPUs")
        logger.info(f"model_kwargs={model_kwargs}")

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs,
    )

    if is_main_process and hasattr(model, 'hf_device_map'):
        logger.info(f"Model Device Map: {model.hf_device_map.items()}")
    elif is_main_process and num_gpus > 1:
        logger.info("Model Device Map:")
        for name, param in model.named_parameters():
            if hasattr(param, 'device'):
                logger.info(f"  {name}: {param.device}")
                break

    # Configure LoRA if enabled
    if model_args.use_peft:
        if is_main_process:
            logger.info("Fine-tuning method: LoRA(PEFT)")
        if training_args.gradient_checkpointing:
            logger.warning("Gradient checkpointing is enabled. It may cause issues with LoRA, setting it to False.")
            training_args.gradient_checkpointing = False
        target_modules = model_args.lora_target_modules if model_args.lora_target_modules else None
        if target_modules == 'all' or (target_modules and 'all' in target_modules):
            target_modules = find_all_linear_names(model, int4=model_args.load_in_4bit, int8=model_args.load_in_8bit)
        if is_main_process:
            logger.info(f"Peft target_modules: {target_modules}, lora rank: {model_args.lora_r}, ")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
        )
        model = get_peft_model(model, peft_config)
        # Fixed FP16 ValueError for quantized models
        for param in filter(lambda p: p.requires_grad, model.parameters()):
            param.data = param.data.to(torch.float32)
        model.print_trainable_parameters()
    else:
        if is_main_process:
            logger.info("Fine-tuning method: Full parameters training")

    if training_args.gradient_checkpointing and getattr(model, "supports_gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        logger.info("Gradient checkpointing enabled.")
    else:
        model.config.use_cache = True
        logger.info("Gradient checkpointing disabled.")

    # Initialize GRPO trainer with distributed training support
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            accuracy_reward,
            format_reward
        ],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset if training_args.eval_strategy != "no" else None,
    )
    logger.info("*** GRPO Trainer initialized ***")
    logger.debug(f"Trainer: {trainer}")

    # Training
    last_checkpoint = get_checkpoint(training_args)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        if is_main_process:
            logger.info(f"Checkpoint detected, resuming training at {last_checkpoint}.")

    if is_main_process:
        logger.info(
            f'*** Starting training {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for '
            f'{training_args.num_train_epochs} epochs ***'
        )

    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    # Log and save metrics on main process
    if is_main_process:
        metrics = train_result.metrics
        metrics["train_samples"] = len(train_dataset)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        logger.info("*** Training complete ***")
        logger.info("*** Save model ***")

    # Save model
    trainer.model.config.use_cache = True
    if is_main_process:
        trainer.save_model(training_args.output_dir)
        logger.info(f"Model saved to {training_args.output_dir}")

    training_args.distributed_state.wait_for_everyone()

    if is_main_process:
        tokenizer.save_pretrained(training_args.output_dir)
        logger.info(f"Tokenizer saved to {training_args.output_dir}")

        # Create model card and save config
        kwargs = {
            "dataset_name": script_args.dataset_name,
            "tags": ["r1", "grpo"],
        }
        trainer.create_model_card(**kwargs)
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    if is_main_process:
        logger.info("*** Training complete! ***")


def main():
    parser = TrlParser((ModelConfig, ScriptArguments, GRPOConfig))
    model_args, script_args, training_args = parser.parse_args_and_config()

    # Run the main training loop
    grpo_train(model_args, script_args, training_args)


if __name__ == "__main__":
    main()
