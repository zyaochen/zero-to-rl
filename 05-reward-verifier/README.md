# RL-05 奖励模型与 RLVR 可验证奖励：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/05-reward-verifier.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/05-reward-verifier.md](../book/05-reward-verifier.md)，量化对比标量奖励模型（Bradley-Terry 偏好损失、ORM 与 PRM 信用分配、Goodhart 过优化坍塌）与 RLVR 可验证奖励（数学规则与代码沙箱队列尾延迟、同步气泡及 GPU 与 CPU 成本配比）。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_verifier.py` | Python 3.9+ | Bradley-Terry 损失与 ORM/PRM 信噪比、Goodhart 缩放律、RLVR 沙箱队列气泡、GPU RM 与 CPU 沙箱成本配比 | 第 1 到 5 章 |
| `test_verifier.py` | Python 3.9+ | 12 项单元测试，覆盖损失平衡点、SNR 衰减、Goodhart 峰值、沙箱排队与成本单调性 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_verifier.py --scenario all

# 分场景运行
python3 sim_verifier.py --scenario bt-loss
python3 sim_verifier.py --scenario hacking
python3 sim_verifier.py --scenario sandbox
python3 sim_verifier.py --scenario throughput

# 单元测试（标准库或 pytest 均可）
python3 -m unittest test_verifier.py -v
pytest -q test_verifier.py
```
