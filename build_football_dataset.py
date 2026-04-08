# -*- coding: utf-8 -*-
"""
批量清洗并筛选多个 JSONL 文件中的足球相关数据。

使用示例：
python build_football_dataset.py \
    --input_glob "./my_data/**/*.jsonl" \
    --out_filtered "./data/football/football_filtered.jsonl" \
    --out_corpus "./data/football/football_corpus.txt" \
    --out_sft "./data/football/football_sft.jsonl"

说明：
- 默认仅当记录本身包含问答字段时，才导出为 SFT 样本。
- 可使用 --auto_generate_qa_from_news 从标题/正文自动生成简易问答。
"""

import argparse
import glob
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False


FOOTBALL_KEYWORDS = {
    # 基础足球词
    "足球", "国足", "男足", "女足", "中超", "中甲", "中乙", "足协杯", "亚冠", "欧冠", "欧联", "欧协联",
    "世界杯", "世预赛", "亚洲杯", "欧洲杯", "英超", "西甲", "意甲", "德甲", "法甲", "荷甲", "葡超",
    "欧国联", "点球", "越位", "任意球", "角球", "红牌", "黄牌", "帽子戏法", "梅开二度",

    # 热门球队（中英文译名）
    "皇家马德里", "皇马", "巴塞罗那", "巴萨", "马德里竞技", "马竞", "塞维利亚",
    "曼联", "曼城", "利物浦", "阿森纳", "切尔西", "热刺", "托特纳姆",
    "尤文图斯", "ac米兰", "国际米兰", "国米", "那不勒斯", "拉齐奥",
    "拜仁", "拜仁慕尼黑", "多特蒙德", "勒沃库森", "莱比锡",
    "巴黎圣日耳曼",

    # 热门球员（中文常用名）
    "梅西", "c罗", "内马尔", "姆巴佩", "哈兰德", "凯恩", "贝林厄姆", "莫德里奇", "德布劳内",
    "萨拉赫", "莱万", "维尼修斯", "亚马尔", "孙兴慜", "武磊", "张玉宁",
}

# 核心足球锚点词：用于提升筛选精度，避免仅靠弱相关词误判。
CORE_FOOTBALL_KEYWORDS = {
    "足球", "国足", "中超", "英超", "西甲", "意甲", "德甲", "法甲",
    "欧冠", "欧联", "亚冠", "世界杯", "世预赛", "亚洲杯", "欧洲杯",
    "越位", "点球", "任意球", "角球",
}

# 常见非足球语境词；若文本同时命中明确足球词，仍可保留。
EXCLUDE_CONTEXT_KEYWORDS = {
    "橄榄球", "nfl", "super bowl", "超级碗", "美式足球", "腰旗橄榄球",
}

# 其他运动关键词：如果大量命中而足球命中较弱，通常是误入样本。
OTHER_SPORTS_KEYWORDS = {
    "篮球", "nba", "cba", "wnba", "扣篮", "三分球",
    "网球", "atp", "wta", "大满贯",
    "乒乓", "羽毛球", "排球", "棒球", "冰球", "高尔夫", "斯诺克", "f1", "赛车",
    "电竞", "英雄联盟", "dota", "csgo", "王者荣耀",
}

NOISE_PATTERNS = [
    r"http[s]?://",
    r"www\.",
    r"扫码",
    r"点击(链接|查看)",
    r"关注(我们|公众号)",
    r"免责声明",
]


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def chinese_ratio(text: str) -> float:
    if not text:
        return 0.0
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    if not zh_chars:
        return 0.0
    # 分母剔除空白字符，使中文占比更稳定
    no_space = re.sub(r"\s+", "", text)
    if not no_space:
        return 0.0
    return len(zh_chars) / len(no_space)


def is_noisy_text(text: str) -> bool:
    t = normalize_text(text)
    for p in NOISE_PATTERNS:
        if re.search(p, t):
            return True
    # 重复标点/符号噪声
    if re.search(r"([!！?？。,.，])\1{4,}", t):
        return True
    return False


def text_hash(text: str) -> str:
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def count_keyword_hits(text: str, keywords: set) -> int:
    return sum(1 for k in keywords if k in text)


def analyze_relevance(text: str) -> Dict[str, int]:
    t = normalize_text(text)
    football_hits = count_keyword_hits(t, FOOTBALL_KEYWORDS)
    core_hits = count_keyword_hits(t, CORE_FOOTBALL_KEYWORDS)
    other_hits = count_keyword_hits(t, OTHER_SPORTS_KEYWORDS)
    has_exclude = 1 if any(k in t for k in EXCLUDE_CONTEXT_KEYWORDS) else 0
    return {
        "football_hits": football_hits,
        "core_hits": core_hits,
        "other_hits": other_hits,
        "has_exclude": has_exclude,
    }


def calc_quality_score(text: str) -> float:
    """根据文本长度、中文占比和噪声情况估计质量分（0-1）。"""
    n = len(text)
    zh = chinese_ratio(text)

    if n < 50:
        len_score = 0.2
    elif n < 120:
        len_score = 0.5
    elif n <= 1800:
        len_score = 1.0
    elif n <= 6000:
        # 超长文本给予轻微衰减，避免极长脏样本挤占配额
        len_score = max(0.5, 1.0 - (n - 1800) / 8400)
    else:
        len_score = 0.3

    zh_score = min(1.0, zh / 0.7) if zh > 0 else 0.0
    noise_penalty = 0.35 if is_noisy_text(text) else 0.0
    score = 0.55 * zh_score + 0.45 * len_score - noise_penalty
    return max(0.0, min(1.0, score))


def calc_relevance_score(details: Dict[str, int], min_football_hits: int, min_core_hits: int) -> float:
    """根据关键词命中强度估计相关性分（0-1）。"""
    football_hits = details["football_hits"]
    core_hits = details["core_hits"]
    other_hits = details["other_hits"]
    has_exclude = details["has_exclude"]

    football_target = max(1, min_football_hits)
    core_target = max(1, min_core_hits)

    base = 0.6 * min(1.0, football_hits / football_target) + 0.4 * min(1.0, core_hits / core_target)
    if other_hits > 0 and football_hits <= other_hits + 1:
        base -= 0.25
    if has_exclude and core_hits == 0:
        base -= 0.25
    return max(0.0, min(1.0, base))


def safe_get_str(obj: Dict, key: str) -> str:
    v = obj.get(key)
    if isinstance(v, str):
        return v.strip()
    return ""


def extract_text(record: Dict) -> str:
    """从多种 JSONL 字段结构中抽取代表性文本。"""
    # 1) 常见长文本/新闻字段
    candidates = [
        "text", "content", "body", "article", "news", "context", "document", "doc", "description"
    ]
    title_candidates = ["title", "headline", "name"]

    title = ""
    for t in title_candidates:
        title = safe_get_str(record, t)
        if title:
            break

    content = ""
    for c in candidates:
        content = safe_get_str(record, c)
        if content:
            break

    if title or content:
        return (title + "\n" + content).strip()

    # 2) 问答类字段
    q = safe_get_str(record, "question") or safe_get_str(record, "query") or safe_get_str(record, "instruction")
    a = safe_get_str(record, "answer") or safe_get_str(record, "output") or safe_get_str(record, "response")
    if q or a:
        return (q + "\n" + a).strip()

    # 3) ShareGPT 风格字段
    conversations = record.get("conversations")
    if isinstance(conversations, list):
        segs = []
        for turn in conversations:
            if isinstance(turn, dict):
                v = turn.get("value")
                if isinstance(v, str) and v.strip():
                    segs.append(v.strip())
        if segs:
            return "\n".join(segs)

    return ""


def extract_qa(record: Dict) -> Tuple[str, str]:
    """尝试从记录中提取问答字段。"""
    q = safe_get_str(record, "question") or safe_get_str(record, "query") or safe_get_str(record, "instruction")
    a = safe_get_str(record, "answer") or safe_get_str(record, "output") or safe_get_str(record, "response")
    if q and a:
        return q, a
    return "", ""


def is_football_related(
    text: str,
    min_football_hits: int = 2,
    min_core_hits: int = 1,
    allow_mixed_sports: bool = False,
) -> bool:
    t = normalize_text(text)
    if not t:
        return False

    # 足球关键词命中数必须达到一定阈值，且核心足球锚点词也要有一定命中，才能视为相关。
    football_hits = count_keyword_hits(t, FOOTBALL_KEYWORDS)
    core_hits = count_keyword_hits(t, CORE_FOOTBALL_KEYWORDS)
    if football_hits < min_football_hits or core_hits < min_core_hits:
        return False

    # 如果文本中出现了明显的非足球语境词，但又没有足够的足球锚点词，可能是误入样本。
    has_exclude = any(k in t for k in EXCLUDE_CONTEXT_KEYWORDS)
    has_soccer_hint = ("足球" in t) or ("英超" in t) or ("西甲" in t) or ("欧冠" in t)
    if has_exclude and not has_soccer_hint:
        return False

    if not allow_mixed_sports:
        other_hits = count_keyword_hits(t, OTHER_SPORTS_KEYWORDS)
        # 若其他运动命中较多且足球命中不够强，视为误入。
        if other_hits > 0 and football_hits <= other_hits + 1:
            return False
    return True


def iter_jsonl(path: str, show_progress: bool = False) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        iterator = f
        if show_progress and HAS_TQDM:
            iterator = tqdm(f, desc=f"处理中: {os.path.basename(path)}", unit="行", leave=False)
        for line in iterator:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                continue


def to_sharegpt(q: str, a: str) -> Dict:
    return {
        "conversations": [
            {"from": "human", "value": q},
            {"from": "gpt", "value": a},
        ]
    }


def build_diverse_question(text: str, title: str = "") -> str:
    """生成更贴近真实用户输入的多样化问题。"""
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

    if title:
        if random.random() < 0.65:
            t = random.choice(title_templates)
            return t.format(title=title[:80])

    # 有时模拟口语化提问，提升真实问法覆盖
    colloquial_templates = [
        "这条球讯重点是啥？帮我捋一下。",
        "这场比赛到底发生了什么，给我总结一下。",
        "帮我看下这条新闻，关键点有哪些？",
    ]
    if random.random() < 0.2:
        return random.choice(colloquial_templates)

    return random.choice(base_templates)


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
    # 固定长度，避免提示词过长
    return hits[:max_items]


def _extract_score(text: str) -> Optional[str]:
    m = re.search(r"\b(\d{1,2})\s*[-:：]\s*(\d{1,2})\b", text)
    if not m:
        return None
    return f"{m.group(1)}:{m.group(2)}"


def build_dynamic_question_from_answer(answer: str, title: str = "") -> str:
    """基于答案内容动态生成问句，模拟更真实的用户提问。"""
    t = normalize_text(answer)
    teams = _pick_hits(t, TEAM_KEYWORDS, max_items=2)
    players = _pick_hits(t, PLAYER_KEYWORDS, max_items=2)
    competitions = _pick_hits(t, COMPETITION_KEYWORDS, max_items=1)
    score = _extract_score(answer)

    # 优先构造更具体的事实型问句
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

    # 回退到通用问句
    return build_diverse_question(text=answer, title="")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_glob", type=str, nargs="+", required=True,
                        help="输入 JSONL 文件的 glob 模式，支持一次传多个模式")
    parser.add_argument("--out_filtered", type=str, required=True, help="过滤后 JSONL 输出路径")
    parser.add_argument("--out_cleaned_all", type=str, default="",
                        help="可选：输出清洗后的总数据清单（未做足球相关性筛选）")
    parser.add_argument("--out_corpus", type=str, required=True, help="语料 txt 输出路径（每行一条）")
    parser.add_argument("--out_sft", type=str, required=True, help="SFT（ShareGPT 格式）输出路径")
    parser.add_argument("--min_chars", type=int, default=30)
    parser.add_argument("--max_chars", type=int, default=6000)
    parser.add_argument("--min_chinese_ratio", type=float, default=0.15,
                        help="最小中文字符占比（已剔除空白字符）")
    parser.add_argument("--strict_clean", action="store_true",
                        help="启用严格清洗：中文占比和噪声过滤")
    parser.add_argument("--min_football_hits", type=int, default=4,
                        help="最小足球关键词命中数（建议2-4）")
    parser.add_argument("--min_core_hits", type=int, default=2,
                        help="最小核心足球锚点命中数（建议1-2）")
    parser.add_argument("--min_quality_score", type=float, default=0.45,
                        help="最小质量分（0-1，默认0.45）")
    parser.add_argument("--min_relevance_score", type=float, default=0.50,
                        help="最小相关性分（0-1，默认0.50）")
    parser.add_argument("--allow_mixed_sports", action="store_true",
                        help="允许混合体育内容（默认关闭，更严格）")
    parser.add_argument("--print_file_stats", action="store_true",
                        help="打印每个输入文件的处理统计")
    parser.add_argument("--flush_every", type=int, default=5000,
                        help="每处理多少条刷新一次输出文件，防止占用过多内存")
    parser.add_argument("--show_progress", action="store_true",
                        help="显示处理进度（需要安装 tqdm；未安装则自动降级）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，用于可复现的数据构造")
    parser.add_argument("--question_style", type=str, default="diverse", choices=["fixed", "diverse", "answer_dynamic"],
                        help="自动生成问句风格：fixed=固定模板，diverse=多样化模板，answer_dynamic=基于答案动态生成")
    parser.add_argument(
        "--auto_generate_qa_from_news",
        action="store_true",
        help="当缺少显式问答字段时，从标题/正文自动生成简易问答",
    )
    args = parser.parse_args()
    random.seed(args.seed)

    all_files = []
    for pattern in args.input_glob:
        all_files.extend(glob.glob(pattern, recursive=True))
    files = sorted(set(all_files))
    if not files:
        raise FileNotFoundError(f"未匹配到任何文件：{args.input_glob}")

    os.makedirs(os.path.dirname(args.out_filtered) or ".", exist_ok=True)
    if args.out_cleaned_all:
        os.makedirs(os.path.dirname(args.out_cleaned_all) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_corpus) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_sft) or ".", exist_ok=True)

    total = 0
    parsed = 0
    football_hits = 0
    kept = 0
    dedup_skipped = 0
    ratio_skipped = 0
    noise_skipped = 0
    quality_skipped = 0
    relevance_score_skipped = 0

    seen_hash = set()
    file_stats = defaultdict(lambda: {
        "total": 0,
        "parsed": 0,
        "cleaned": 0,
        "final": 0,
    })

    # 预打开输出文件，避免累积内存
    f_filtered = open(args.out_filtered, "w", encoding="utf-8")
    f_corpus = open(args.out_corpus, "w", encoding="utf-8")
    f_sft = open(args.out_sft, "w", encoding="utf-8")
    f_cleaned = None
    if args.out_cleaned_all:
        f_cleaned = open(args.out_cleaned_all, "w", encoding="utf-8")

    def _maybe_flush(count: int):
        if count % max(1, args.flush_every) == 0:
            f_filtered.flush()
            f_corpus.flush()
            f_sft.flush()
            if f_cleaned:
                f_cleaned.flush()

    file_iter = files
    if args.show_progress and HAS_TQDM:
        file_iter = tqdm(files, desc="文件处理进度", unit="文件")
    elif args.show_progress and not HAS_TQDM:
        print("提示：未安装 tqdm，无法显示进度条。可执行 `pip install tqdm` 开启进度条。")

    for fp in file_iter:
        for rec in iter_jsonl(fp, show_progress=args.show_progress):
            st = file_stats[fp]
            total += 1
            st["total"] += 1
            text = extract_text(rec)
            if not text:
                continue
            parsed += 1
            st["parsed"] += 1

            n = len(text)
            if n < args.min_chars or n > args.max_chars:
                continue

            if args.strict_clean:
                if chinese_ratio(text) < args.min_chinese_ratio:
                    ratio_skipped += 1
                    continue
                if is_noisy_text(text):
                    noise_skipped += 1
                    continue

            quality_score = calc_quality_score(text)
            if quality_score < args.min_quality_score:
                quality_skipped += 1
                continue

            h = text_hash(text)
            if h in seen_hash:
                dedup_skipped += 1
                continue
            seen_hash.add(h)

            if f_cleaned:
                f_cleaned.write(json.dumps({
                    "source_file": fp,
                    "text": text,
                    "quality_score": round(quality_score, 4),
                    "raw": rec,
                }, ensure_ascii=False) + "\n")
            st["cleaned"] += 1

            details = analyze_relevance(text)
            relevance_score = calc_relevance_score(
                details,
                min_football_hits=args.min_football_hits,
                min_core_hits=args.min_core_hits,
            )
            if relevance_score < args.min_relevance_score:
                relevance_score_skipped += 1
                continue

            if not is_football_related(
                text,
                min_football_hits=args.min_football_hits,
                min_core_hits=args.min_core_hits,
                allow_mixed_sports=args.allow_mixed_sports,
            ):
                continue
            football_hits += 1

            kept += 1
            f_filtered.write(json.dumps({
                "source_file": fp,
                "text": text,
                "quality_score": round(quality_score, 4),
                "relevance_score": round(relevance_score, 4),
                "football_hits": details["football_hits"],
                "core_hits": details["core_hits"],
                "other_sports_hits": details["other_hits"],
                "raw": rec,
            }, ensure_ascii=False) + "\n")
            f_corpus.write(text.replace("\n", " ").strip() + "\n")
            st["final"] += 1

            q, a = extract_qa(rec)
            if q and a:
                f_sft.write(json.dumps(to_sharegpt(q, a), ensure_ascii=False) + "\n")
            elif args.auto_generate_qa_from_news:
                title = safe_get_str(rec, "title") or safe_get_str(rec, "headline")
                a = text[:1200]
                if args.question_style == "fixed":
                    if title:
                        q = f"请根据以下足球新闻，概括核心信息并给出事实要点：{title}"
                    else:
                        q = "请根据以下足球内容，概括核心信息并给出事实要点。"
                elif args.question_style == "answer_dynamic":
                    q = build_dynamic_question_from_answer(answer=a, title=title)
                else:
                    q = build_diverse_question(text=text, title=title)
                f_sft.write(json.dumps(to_sharegpt(q, a), ensure_ascii=False) + "\n")

            _maybe_flush(total)

    # 处理完毕，关闭文件
    f_filtered.close()
    f_corpus.close()
    f_sft.close()
    if f_cleaned:
        f_cleaned.close()

    print("=== 足球数据集构建摘要 ===")
    print(f"输入文件数: {len(files)}")
    print(f"扫描总行数: {total}")
    print(f"成功抽取文本行数: {parsed}")
    print(f"命中足球关键词行数: {football_hits}")
    print(f"去重后保留行数: {kept}")
    print(f"去重过滤行数: {dedup_skipped}")
    print(f"中文占比过滤行数: {ratio_skipped}")
    print(f"噪声过滤行数: {noise_skipped}")
    print(f"质量分过滤行数: {quality_skipped}")
    print(f"相关性分过滤行数: {relevance_score_skipped}")
    if args.out_cleaned_all:
        print(f"清洗总清单输出: {args.out_cleaned_all}")
    print(f"过滤结果输出: {args.out_filtered}")
    print(f"语料输出:     {args.out_corpus}")
    print(f"SFT 输出:      {args.out_sft}")

    if args.print_file_stats:
        print("=== 文件级统计（按最终保留数倒序）===")
        ranked = sorted(file_stats.items(), key=lambda x: x[1]["final"], reverse=True)
        for fp, st in ranked:
            print(
                f"{fp} | 扫描={st['total']} | 抽取={st['parsed']} | 清洗保留={st['cleaned']} | 最终保留={st['final']}"
            )


if __name__ == "__main__":
    main()
