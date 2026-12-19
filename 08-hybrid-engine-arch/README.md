# RL-08 RL 训练系统架构：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/08-hybrid-engine-arch.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/08-hybrid-engine-arch.md](../book/08-hybrid-engine-arch.md)，基于共享硬件基线 `common/rl_specs.py`，量化拆解 64 卡 H100 单步 RL 训练四阶段时间账、verl 与 OpenRLHF 和 slime 三类拓扑的吞吐与利用率、同步屏障与有界异步的 ESS 权衡，以及控制面在 8 到 512 卡规模下的扩展瓶颈。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_arch.py` | Python 3.9+ | 四阶段时间账、verl/OpenRLHF/slime 执行拓扑对照、异步滞后与 ESS 权衡、控制面扩展账 | 第 1 到 5 章 |
| `test_arch.py` | Python 3.9+ | 10 项单元测试，验证 Rollout 占比主导、MoE 优势、异步拓扑加速与 SPMD 控制面收益 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_arch.py --scenario all

# 分场景运行
python3 sim_arch.py --scenario step-profile
python3 sim_arch.py --scenario topology
python3 sim_arch.py --scenario async-staleness
python3 sim_arch.py --scenario control-plane

# 单元测试
python3 -m unittest test_arch.py -v
pytest -q test_arch.py
```
