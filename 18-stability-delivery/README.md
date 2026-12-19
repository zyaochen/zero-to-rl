# 18-stability-delivery

RL-18《训练稳定性排查与交付清单：数值精度对齐、确定性复现与 12 类高频故障》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/rl_specs.py` 中的参考模型基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_stability_diag.py` | 模拟推理与训练双引擎对数概率漂移及 TIS 修正、确定性复现与断点续训误差、12 类高频 RL 故障诊断目录、以及 16 项上线前放行门禁评分 | CPU |
| `test_stability_diag.py` | 12 项单元测试，覆盖 FP8/MoE 漂移加剧、TIS 有界性、12 类故障唯一编码、多故障自动分诊与放行评分 | CPU |

## 运行命令

```bash
cd 18-stability-delivery
python3 -m unittest test_stability_diag.py -v
python3 sim_stability_diag.py --scenario all
```

## 单场景命令

```bash
python3 sim_stability_diag.py --scenario precision
python3 sim_stability_diag.py --scenario determinism
python3 sim_stability_diag.py --scenario faults
python3 sim_stability_diag.py --scenario readiness
```
