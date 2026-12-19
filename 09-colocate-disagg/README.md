# RL-09 共置与分离显存调度：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/09-colocate-disagg.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/09-colocate-disagg.md](../book/09-colocate-disagg.md)，基于 `common/rl_specs.py` 建立共置与分离调度的显存、切换与美元成本账本：对比朴素共置与 Sleep Mode L1/L2 单卡峰值与 KV 并发、计算 PCIe Gen5 卸载与恢复开销、扫描 64 卡分离池 Rollout 与 Train 最优配比，并定位 8 到 512 卡集群的成本盈亏平衡点。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_placement.py` | Python 3.9+ | 共置 HBM 峰值与 KV 余量、Sleep L2 PCIe 切换耗时、分离卡池配比扫描、每百万 Token 成本交叉点 | 第 1 到 5 章 |
| `test_placement.py` | Python 3.9+ | 11 项单元测试，验证 OOM 边界、PCIe 带宽反比关系、48:16 最优配比与小大集群成本交叉 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_placement.py --scenario all

# 分场景运行
python3 sim_placement.py --scenario mem-budget
python3 sim_placement.py --scenario sleep-overhead
python3 sim_placement.py --scenario pool-ratio
python3 sim_placement.py --scenario cost-crossover

# 单元测试
python3 -m unittest test_placement.py -v
pytest -q test_placement.py
```
