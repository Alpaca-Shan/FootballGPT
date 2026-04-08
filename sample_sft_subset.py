# -*- coding: utf-8 -*-
"""
从已过滤的足球数据中抽样生成高质量 SFT 子集。
默认策略：
- 提升质量/相关性阈值（质量>=0.55，相关性>=0.65）。
- 按长度分桶（短/中/长，比例 0.4/0.4/0.2），各桶内保留最高分样本。
- 只使用已有问答的样本（不再自动造问答），减少噪声。
- 总量目标 250000，可通过 --target_count 调整到 20~30 万。

用法示例：
python sample_sft_subset.py \
    --input_filtered ./data/football/football_filtered.jsonl \
    --out_filtered_top ./data/football/football_filtered_top.jsonl \
    --out_sft_top ./data/football/football_sft_top.jsonl \
    --target_count 250000 \
    --min_quality_score 0.55 \
    --min_relevance_score 0.65
"""

import argparse
import hashlib
import json
import random
import heapq
import re
from typing import Dict, List, Tuple


def safe_get_str(obj: Dict, key: str) -> str:
    v = obj.get(key)
    return v.strip() if isinstance(v, str) else ""


def extract_qa(record: Dict) -> Tuple[str, str]:
    # 1) 扁平字段（question/answer、instruction/output 等）
    q = safe_get_str(record, "question") or safe_get_str(record, "query") or safe_get_str(record, "instruction")
    a = safe_get_str(record, "answer") or safe_get_str(record, "output") or safe_get_str(record, "response")
    if q and a:
        return q, a

    # 2) ShareGPT 格式
    conversations = record.get("conversations")
    if isinstance(conversations, list):
        human_text = ""
        assistant_text = ""
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            role = safe_get_str(turn, "from").lower()
            value = safe_get_str(turn, "value")
            if not value:
                continue
            if role in {"human", "user"} and not human_text:
                human_text = value
            if role in {"gpt", "assistant"} and not assistant_text:
                assistant_text = value
            if human_text and assistant_text:
                return human_text, assistant_text

    # 3) nested raw 结构
    raw = record.get("raw")
    if isinstance(raw, dict):
        q = safe_get_str(raw, "question") or safe_get_str(raw, "query") or safe_get_str(raw, "instruction")
        a = safe_get_str(raw, "answer") or safe_get_str(raw, "output") or safe_get_str(raw, "response")
        if q and a:
            return q, a

    return q, a


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


TEAM_KEYWORDS = {
    "皇家马德里", "皇马", "巴塞罗那", "巴萨", "马德里竞技", "马竞", "塞维利亚",
    "曼联", "曼城", "利物浦", "阿森纳", "切尔西", "热刺", "托特纳姆",
    "尤文图斯", "ac米兰", "国际米兰", "国米", "那不勒斯", "拉齐奥",
    "拜仁", "拜仁慕尼黑", "多特蒙德", "勒沃库森", "莱比锡", "巴黎圣日耳曼",
    "国足", "中国男足", "中国女足",
}

PLAYER_KEYWORDS = {
    "梅西", "c罗", "内马尔", "姆巴佩", "哈兰德", "凯恩", "贝林厄姆", "莫德里奇", "德布劳内",
    "萨拉赫", "莱万", "维尼修斯", "亚马尔", "孙兴慜", "武磊", "张玉宁",
}

COMPETITION_KEYWORDS = {
    "欧冠", "欧联", "亚冠", "世界杯", "世预赛", "亚洲杯", "欧洲杯", "英超", "西甲", "意甲", "德甲", "法甲", "中超",
}


def _pick_hits(text: str, candidates: set, max_items: int = 2) -> List[str]:
    hits = [k for k in candidates if k in text]
    return hits[:max_items]


def _extract_score(text: str):
    m = re.search(r"\b(\d{1,2})\s*[-:：]\s*(\d{1,2})\b", text)
    if not m:
        return None
    return f"{m.group(1)}:{m.group(2)}"


def build_diverse_question(text: str, title: str = "") -> str:
    base_templates = [
        "请概括这条足球资讯的核心信息，并列出关键事实。",
        "这段足球内容讲了什么？请提炼要点。",
        "帮我快速总结这条足球新闻，按要点输出。",
        "请提取这段内容里的比赛事实（球队、比分、时间、人物）。",
        "请用简洁中文总结，并给出关键信息清单。",
        "请做一个足球新闻摘要，重点保留事实细节。",
    ]

    title_templates = [
        "围绕“{title}”这条消息，请总结核心信息并列出事实要点。",
        "请解读这条新闻：{title}，并提炼关键事实。",
        "关于“{title}”，请给出简明摘要和重点信息。",
        "请基于标题“{title}”总结主要内容，避免遗漏关键事实。",
    ]

    if title and random.random() < 0.65:
        return random.choice(title_templates).format(title=title[:80])

    colloquial_templates = [
        "这条球讯重点是啥？帮我捋一下。",
        "这场比赛到底发生了什么，给我总结一下。",
        "帮我看下这条新闻，关键点有哪些？",
    ]
    if random.random() < 0.2:
        return random.choice(colloquial_templates)

    return random.choice(base_templates)


def build_dynamic_question_from_answer(answer: str, title: str = "") -> str:
    t = normalize_text(answer)
    teams = _pick_hits(t, TEAM_KEYWORDS, max_items=2)
    players = _pick_hits(t, PLAYER_KEYWORDS, max_items=2)
    competitions = _pick_hits(t, COMPETITION_KEYWORDS, max_items=1)
    score = _extract_score(answer)

    if len(teams) >= 2 and score:
        team_a, team_b = teams[0], teams[1]
        templates = [
            f"{team_a}对阵{team_b}这场比赛结果如何？请补充关键事实。",
            f"{team_a}和{team_b}这场球的比分与关键过程是什么？",
            f"请解读{team_a} vs {team_b}（比分{score}）这场比赛。",
        ]
        return random.choice(templates)

    if len(teams) >= 1 and len(players) >= 1:
        templates = [
            f"{players[0]}在{teams[0]}相关比赛中的表现如何？请给出要点。",
            f"结合{teams[0]}这条资讯，{players[0]}的关键贡献是什么？",
        ]
        return random.choice(templates)

    if competitions:
        c = competitions[0]
        templates = [
            f"这条{c}资讯的核心信息是什么？请提炼关键事实。",
            f"请总结这场{c}相关内容，并列出重点。",
        ]
        return random.choice(templates)

    if title:
        templates = [
            f"围绕“{title[:80]}”这条消息，请给出简明解读。",
            f"请根据这条新闻“{title[:80]}”提炼关键信息。",
        ]
        return random.choice(templates)

    return build_diverse_question(text=answer, title="")


def build_fallback_question(text: str, title: str = "", question_style: str = "answer_dynamic") -> str:
    if question_style == "fixed":
        if "比赛" in text or "比分" in text or "联赛" in text:
            return "请概括这条足球资讯的比赛结果与关键信息。"
        if "转会" in text or "签约" in text:
            return "请概括这条足球资讯中的转会/签约要点。"
        return "请概括这条足球资讯的关键事实。"
    if question_style == "diverse":
        return build_diverse_question(text=text, title=title)
    return build_dynamic_question_from_answer(answer=text, title=title)


def to_sharegpt(q: str, a: str) -> Dict:
    return {
        "conversations": [
            {"from": "human", "value": q},
            {"from": "gpt", "value": a},
        ]
    }


def text_hash(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()


def bucket_name(n_chars: int) -> str:
    if n_chars <= 400:
        return "short"
    if n_chars <= 1200:
        return "medium"
    return "long"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_filtered", type=str, required=True, help="含 quality/relevance 分的过滤文件")
    parser.add_argument("--out_filtered_top", type=str, required=True, help="输出抽样后的过滤文件")
    parser.add_argument("--out_sft_top", type=str, required=True, help="输出抽样后的 SFT 文件")
    parser.add_argument("--target_count", type=int, default=250000, help="目标样本量，建议 200000-300000")
    parser.add_argument("--min_quality_score", type=float, default=0.55, help="质量分下限")
    parser.add_argument("--min_relevance_score", type=float, default=0.65, help="相关性分下限")
    parser.add_argument("--max_chars", type=int, default=2048,
                        help="最大字符长度，超出则丢弃；<=0 表示不限制")
    parser.add_argument("--max_q_chars", type=int, default=256,
                        help="问题最大字符长度，超出则截断；<=0 表示不截断")
    parser.add_argument("--max_a_chars", type=int, default=1200,
                        help="答案最大字符长度，超出则截断；<=0 表示不截断")
    parser.add_argument("--question_style", type=str, default="answer_dynamic",
                        choices=["fixed", "diverse", "answer_dynamic"],
                        help="兜底问句风格：fixed=固定模板，diverse=多样化模板，answer_dynamic=基于答案动态生成")
    parser.add_argument("--allow_fallback_qa", type=lambda x: str(x).lower() in ["1", "true", "yes"],
                        default=True, help="当样本无显式问答时，是否用 text 自动构造问答")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    bucket_ratio = {
        "short": 0.4,
        "medium": 0.4,
        "long": 0.2,
    }
    bucket_target = {b: int(args.target_count * r) for b, r in bucket_ratio.items()}

    # 每个桶用最小堆保留 top 样本，元素：(score, idx, data)
    heaps: Dict[str, List[Tuple[float, int, Dict]]] = {"short": [], "medium": [], "long": []}
    seen = set()
    kept = 0
    total = 0
    accepted = 0

    with open(args.input_filtered, "r", encoding="utf-8") as f:
        for line in f:
            total += 1
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = obj.get("text") or ""
            if not text:
                continue
            if args.max_chars > 0 and len(text) > args.max_chars:
                continue
            h = text_hash(text)
            if h in seen:
                continue
            seen.add(h)

            qs = obj.get("quality_score", 0.0)
            rs = obj.get("relevance_score", 0.0)
            if qs < args.min_quality_score or rs < args.min_relevance_score:
                continue

            q, a = extract_qa(obj)
            if not (q and a) and args.allow_fallback_qa:
                # football_filtered.jsonl 常见为仅 text + score，无显式 QA
                title = safe_get_str(obj, "title") or safe_get_str(obj.get("raw", {}), "title")
                q = build_fallback_question(text=text, title=title, question_style=args.question_style)
                a = text
            if not (q and a):
                continue

            # 截断问答以适配 3B 的上下文预算
            if args.max_q_chars > 0 and len(q) > args.max_q_chars:
                q = q[: args.max_q_chars]
            if args.max_a_chars > 0 and len(a) > args.max_a_chars:
                a = a[: args.max_a_chars]

            n_chars = len(text)
            b = bucket_name(n_chars)
            score = 0.6 * rs + 0.4 * qs

            heap = heaps[b]
            idx = total  # 仅为保持唯一性，堆排序用
            if len(heap) < bucket_target[b]:
                heapq.heappush(heap, (score, idx, obj, q, a))
                accepted += 1
            else:
                if heap and score > heap[0][0]:
                    heapq.heapreplace(heap, (score, idx, obj, q, a))

    # 汇总并按得分降序
    selected = []
    for b, heap in heaps.items():
        while heap:
            score, idx, obj, q, a = heapq.heappop(heap)
            selected.append((score, obj, q, a))
    selected.sort(key=lambda x: x[0], reverse=True)
    kept = len(selected)

    with open(args.out_filtered_top, "w", encoding="utf-8") as f1, open(args.out_sft_top, "w", encoding="utf-8") as f2:
        for score, obj, q, a in selected:
            obj_out = {
                "source_file": obj.get("source_file"),
                "text": obj.get("text"),
                "quality_score": obj.get("quality_score"),
                "relevance_score": obj.get("relevance_score"),
                "football_hits": obj.get("football_hits"),
                "core_hits": obj.get("core_hits"),
                "other_sports_hits": obj.get("other_sports_hits"),
                "score": round(score, 4),
            }
            f1.write(json.dumps(obj_out, ensure_ascii=False) + "\n")
            f2.write(json.dumps(to_sharegpt(q, a), ensure_ascii=False) + "\n")

    print("=== 高质量 SFT 抽样摘要 ===")
    print(f"输入总行数: {total}")
    print(f"去重后样本: {len(seen)}")
    print(f"选中样本:   {kept}")
    print(f"目标样本:   {args.target_count}")
    print("长度桶目标/实得:")
    print(f"  short 目标 {bucket_target['short']}, 实得 {min(bucket_target['short'], kept)}")
    print(f"  medium目标 {bucket_target['medium']}, 实得 {min(bucket_target['medium'], kept)}")
    print(f"  long   目标 {bucket_target['long']}, 实得 {min(bucket_target['long'], kept)}")


if __name__ == "__main__":
    main()
