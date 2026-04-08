# FootballGPT: Training Football GPT Model

### 1. 数据构建、GRPO奖励设计具体流程见docs

### 2. GRPO pipeline: 下载开源模型 -> 下载公开数据集 -> 逐步构建SFT数据 -> bash run_sft_qwen3_4b.sh -> bash run_grpo.sh -> 利用 lm-eval 框架评估

### 3. PPO pipeline: 下载开源模型 -> 下载公开数据集 -> 逐步构建SFT数据 -> bash run_sft_qwen3_4b.sh -> 逐步构建DPO偏好对数据 -> bash run_rm_qwen3_4b.sh -> bash run_ppo.sh -> 利用 lm-eval 框架评估

### 4. DPO pipeline: 下载开源模型 -> 下载公开数据集 -> 逐步构建SFT数据 -> bash run_sft_qwen3_4b.sh -> 逐步构建DPO偏好对数据 -> bash run_dpo_qwen3_4b.sh -> 利用 lm-eval 框架评估
