# 16-reward-hacking

RL-16《Reward Hacking 与策略坍塌检测：KL 漂移、长度爆炸、熵崩塌与自动止损》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/rl_specs.py` 中的 GPU 成本基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_collapse_guard.py` | 模拟健康基线与四类典型坍塌轨迹、KL 控制器与无偏 k3 估计量、Clip-Higher 与软超长惩罚、以及多信号滞回熔断状态机 | CPU |
| `test_collapse_guard.py` | 12 项单元测试，覆盖四类故障特征、k3 非负性、熵半衰期延长、复合熔断零误报与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 16-reward-hacking
python3 -m unittest test_collapse_guard.py -v
python3 sim_collapse_guard.py --scenario all
```

## 单场景命令

```bash
python3 sim_collapse_guard.py --scenario modes
python3 sim_collapse_guard.py --scenario kl
python3 sim_collapse_guard.py --scenario entropy
python3 sim_collapse_guard.py --scenario guard
```
