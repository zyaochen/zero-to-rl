# 04-dpo-preference

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/04-dpo-preference.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

RL-04 偏好对齐与 DPO 家族配套代码。定量仿真 DPO、IPO、SimPO 与 DPO+NLL 的梯度推动力与过靶回拉机制、共享特征耦合下的似然坍塌轨迹、求和与长度归一化对数概率在不同回复长度比下的偏置翻转、四种参考模型工程方案（未分片常驻、ZeRO-3 分片、LoRA 禁用适配器、离线预计算 / SimPO）的显存与 100k 偏好对成本账，以及噪声标签下的 KL 漂移对比。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_dpo.py` | CPU | 梯度动力学与似然坍塌、长度偏置翻转、四类 Ref 工程方案账本、噪声偏好鲁棒性仿真 | 第 1、2、4、5 章 |
| `test_dpo.py` | CPU | 10 个单元测试（IPO 过靶反向回拉、似然坍塌与 NLL 锚定、长度比翻转符号、四类 Ref 显存对比、噪声不动点） | 全章 |

## 运行

```bash
cd zero-to-rl/04-dpo-preference
python3 -m unittest test_dpo.py -v
python3 sim_dpo.py --scenario all
python3 sim_dpo.py --scenario dynamics
python3 sim_dpo.py --scenario length_bias
python3 sim_dpo.py --scenario ref_memory --model qwen3.8-27b --gpu h100-80g
python3 sim_dpo.py --scenario variants
```
