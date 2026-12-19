# RL-07 GRPO、Dr.GRPO 与 DAPO：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/07-grpo-dapo.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/07-grpo-dapo.md](../book/07-grpo-dapo.md)，量化分析 GRPO 去 Critic 后的组内采样零梯度概率与基线标准误、标准 GRPO 的长度与难度偏差（对比 Dr.GRPO 与 DAPO Token 级损失）、对称裁剪与 DAPO Clip-Higher 的熵演化差异，以及动态采样过采样倍率与软超长惩罚曲线。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_grpo.py` | Python 3.9+ | 组采样零梯度率与标准误、长度与难度权重偏差、Clip-Higher 探索与熵演化、DAPO 动态采样与软惩罚 | 第 1 到 5 章 |
| `test_grpo.py` | Python 3.9+ | 11 项单元测试，验证零梯度公式、8 倍长度偏差消除、Clip-Higher 探索上界与动态采样增益 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_grpo.py --scenario all

# 分场景运行
python3 sim_grpo.py --scenario group-var
python3 sim_grpo.py --scenario length-bias
python3 sim_grpo.py --scenario clip-higher
python3 sim_grpo.py --scenario dynamic-sampling

# 单元测试
python3 -m unittest test_grpo.py -v
pytest -q test_grpo.py
```
