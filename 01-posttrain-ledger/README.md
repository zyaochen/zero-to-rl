# 01-posttrain-ledger

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/01-posttrain-ledger.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

RL-01 后训练账本配套代码。基于 `common/rl_specs.py` 中的 5 个代表模型（Qwen3-8B、Qwen3.8-27B、Qwen3.5-35B-A3B、Llama-3-70B、DeepSeek-V3-671B）与 4 款 GPU（RTX PRO 6000 96G、H100 SXM 80G、H200 SXM 141G、B200 SXM 180G），量化核算 SFT、DPO、GRPO、PPO 四种范式的静态显存、激活与词表 Logits 峰值、Rollout KV Cache、单步耗时拆解与集群预算。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_ledger.py` | CPU | 四范式单卡显存账、单步耗时拆解与 G 扫描、5 模型基线表、跨卡集群定容与预算 | 第 1、2、4、5 章 |
| `test_ledger.py` | CPU | 12 个物理不变量与数值断言单元测试（静态字节比、ZeRO-3 线性缩放、大词表 Logits 尖峰、MoE 显存算力背离等） | 全章 |

## 运行

```bash
cd zero-to-rl/01-posttrain-ledger
python3 -m unittest test_ledger.py -v
python3 sim_ledger.py --scenario all
python3 sim_ledger.py --scenario memory --model qwen3.8-27b --gpu h100-80g --gpus 8 --zero 3
python3 sim_ledger.py --scenario step_time --model qwen3.8-27b --gpu h100-80g --gpus 8 --group-size 8
python3 sim_ledger.py --scenario models
python3 sim_ledger.py --scenario cluster --model qwen3.8-27b --gpu h100-80g
```
