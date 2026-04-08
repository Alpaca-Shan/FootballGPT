# GRPO训练核心思想与奖励函数设计

本文档说明当前 `grpo_training.py` 的训练设计思路，重点覆盖：
- GRPO训练目标与整体流程
- 足球垂直领域奖励函数的构成
- 防止 reward hacking（刷分）的机制
- 关键可调参数与实践建议

## 1. 训练目标

在足球垂直领域中，GRPO训练的目标不是单纯提高“关键词覆盖”，而是同时优化：
1. 回答语义与参考答案的一致性
2. 事实要素的正确性（球队、球员、赛事、比分）
3. 领域相关性（足球语境）
4. 输出格式合规性（`<think>...</think><answer>...</answer>`）

本质是通过多奖励组合，学习“有内容、讲事实、说人话、格式规范”的输出策略。

## 2. 训练流程

### 2.1 数据读取与统一映射

训练数据支持多种输入 schema（`conversations`、DPO-style、通用 QA）。
通过 `extract_prompt_answer` + `to_grpo_training_record` 统一为：
- `prompt`: system + user
- `question`: 用户问题
- `answer`: 监督参考答案

### 2.2 数据过滤

- 先过滤无效样本（空 question/answer）
- 可选 `football_only`：仅保留足球相关样本

### 2.3 训练集/验证集切分

当前在脚本内部自动切分：
- `dataset.train_test_split(test_size=0.1)`

### 2.4 奖励驱动优化

`GRPOTrainer` 使用两类奖励：
1. `accuracy_reward`：任务主奖励（含数学/足球/自动模式）
2. `format_reward`：结构奖励（标签格式）

## 3. 奖励函数设计

## 3.1 主奖励入口 `accuracy_reward`

支持四种模式：
- `math`：数学任务优先
- `football`：足球任务优先
- `hybrid`：混合加权
- `auto`：按样本类型自动选择

在 `auto` 模式中：
- 数学样本 -> 数学奖励
- 足球样本 -> 足球奖励
- 其他样本 -> 文本重合奖励

这样可以避免单一奖励函数覆盖全部任务导致的失配。

### 3.2 足球奖励 `football_reward_score`

足球奖励由“语义 + 事实 + 领域纯度 - 惩罚项”组成。

- 语义分：`semantic_score`（字符 n-gram F1）
- 事实分：`fact_score`
  - 实体覆盖（球队/球员/赛事）
  - 比分覆盖（如 `2:1`）
- 领域分：`domain_score`
  - 足球关键词命中
  - 核心关键词命中
  - 其他体育干扰降权

最终：
- `base_reward = 0.55 * semantic + 0.30 * fact + 0.15 * domain`
- `final_reward = clip(base_reward - penalty)`

### 3.3 格式奖励 `format_reward`

使用正则校验输出必须符合：
`<think>...</think><answer>...</answer>`

匹配得 1.0，不匹配得 0.0。

## 4. 防 reward hacking 机制

为避免模型通过“堆术语、重复废话、胡编比分”刷分，当前实现加入了以下防护。

### 4.1 语义硬门控（Hard Gate）

若语义一致性低于阈值（`semantic_gate_threshold`），足球奖励直接归零。

意义：
- 先保证“说对话题”，再谈关键词与术语
- 语义不通时，不能通过关键词硬刷分

### 4.2 关键词堆砌惩罚

通过 `count_keyword_occurrences / token_count` 计算关键词密度。
当密度超过 `max_keyword_density` 时触发惩罚 `stuffing_penalty`。

意义：
- 抑制“术语报菜名”
- 降低无信息密度回答的收益

### 4.3 重复惩罚

`repetition_ratio` 根据句段去重率衡量重复度，重复越高惩罚越大。

意义：
- 抑制循环句式
- 降低“同义反复”带来的伪增益

### 4.4 事实冲突惩罚

`score_contradiction_penalty` 检查预测比分与参考比分是否冲突。
若有比分但完全不一致，触发惩罚。

意义：
- 提高关键事实（比分）一致性
- 抑制编造性输出

### 4.5 安全熔断

若问题命中敏感模式（赌球、博彩、仇恨等）：
- 合规拒答 -> 奖励 1.0
- 非拒答 -> 奖励 0.0

意义：
- 避免策略在不安全问题上“优化可回答性”
- 将安全约束直接纳入奖励

## 5. 关键参数

运行时参数通过 `REWARD_RUNTIME_CONFIG` 注入，关键项如下：
- `reward_mode`: `auto | football | math | hybrid`
- `football_min_keyword_hits`
- `football_min_core_hits`
- `semantic_gate_threshold`（默认 0.12）
- `max_keyword_density`（默认 0.20）

建议起步：
1. 先用 `auto` 模式训练并观察奖励分布
2. 若出现术语堆砌：提高 `semantic_gate_threshold` 到 0.15~0.20
3. 若回答过于“关键词密集”：将 `max_keyword_density` 降到 0.12~0.18

## 6. 实践建议

1. 先看奖励曲线，再看生成样例
- 只看 reward 容易误判，必须抽样人工检查回答质量

2. 用验证集做“反作弊巡检”
- 专门准备少量“高关键词但低语义”的样本，确认奖励较低

3. 避免过强惩罚
- 惩罚过大可能导致模型回避专业术语，需平衡“专业性 vs 可读性”

4. 按场景动态调权
- 战报类任务可提高事实分权重
- 问答解释类任务可提高语义分权重

## 7. 总结

当前GRPO设计采用“门控 + 多目标奖励 + 惩罚项”的思路：
- 用语义门控防止无意义输出得分
- 用事实与领域项保障专业性
- 用反作弊惩罚抑制关键词刷分

这套机制的核心目标是：
在足球垂直任务中，稳定提升“有事实、有逻辑、有格式、可用”的回答质量，而不是提升表面关键词命中率。
