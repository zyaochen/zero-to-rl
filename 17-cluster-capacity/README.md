# 17-cluster-capacity

RL-17《端到端 RL 集群容量与成本账：从 8 卡实验到 512 卡推理型大模型上线》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，直接复用 `common/rl_specs.py` 中的 5 款参考模型与 4 款 GPU 基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_cluster_cost.py` | 核算 8 卡到 512 卡五档扩展阶梯、共置混合引擎与异构分离配比扫描、四款 GPU 选型经济学、以及 512 卡完整活动 TCO 与回滚税 | CPU |
| `test_cluster_cost.py` | 12 项单元测试，覆盖 MoE 与稠密模型步耗时对比、分离配比单调性、ZeRO-3 最低卡数与 TCO 账本求和校验 | CPU |

## 运行命令

```bash
cd 17-cluster-capacity
python3 -m unittest test_cluster_cost.py -v
python3 sim_cluster_cost.py --scenario all
```

## 单场景命令

```bash
python3 sim_cluster_cost.py --scenario ladder
python3 sim_cluster_cost.py --scenario split
python3 sim_cluster_cost.py --scenario hardware
python3 sim_cluster_cost.py --scenario tco
```
