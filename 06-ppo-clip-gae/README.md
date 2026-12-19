# RL-06 PPO 裁剪与广义优势估计：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/06-ppo-clip-gae.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/06-ppo-clip-gae.md](../book/06-ppo-clip-gae.md)，量化演示 PPO 双侧裁剪代理目标与多 Epoch 漂移、长 CoT 下的 GAE 偏差与方差权衡、Schulman k1/k2/k3 KL 估计器方差对照、Critic 冷启动预热效应，以及四模型 PPO 在 ZeRO-3 下的单卡静态显存账本。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_ppo.py` | Python 3.9+ | PPO 双侧裁剪与多 Epoch 漂移、GAE 长链信用保留、KL 估计器与 Critic 预热、四模型 HBM 显存账本 | 第 1 到 5 章 |
| `test_ppo.py` | Python 3.9+ | 12 项单元测试，校验双侧梯度截断、GAE 边界特例、KL 无偏性与四模型显存关系 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_ppo.py --scenario all

# 分场景运行
python3 sim_ppo.py --scenario clip
python3 sim_ppo.py --scenario gae
python3 sim_ppo.py --scenario kl-ctrl
python3 sim_ppo.py --scenario memory

# 单元测试
python3 -m unittest test_ppo.py -v
pytest -q test_ppo.py
```
