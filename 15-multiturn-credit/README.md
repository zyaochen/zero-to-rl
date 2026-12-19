# 15-multiturn-credit

RL-15《多轮工具轨迹的 Credit Assignment：轮级掩码、分支树采样与过程奖励》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/rl_specs.py` 中的 KV cache 几何基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_multiturn_credit.py` | 模拟多轮环境输出掩码信噪比、平铺采样与分支树采样的 KV 复用及优势方差对比、ORM/噪声 PRM/混合验证器归因精度、以及轮级与词元级 GAE 衰减账 | CPU |
| `test_multiturn_credit.py` | 12 项单元测试，覆盖掩码信噪比、分支树方差缩减、PRM 阈值拐点、GAE 衰减边界与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 15-multiturn-credit
python3 -m unittest test_multiturn_credit.py -v
python3 sim_multiturn_credit.py --scenario all
```

## 单场景命令

```bash
python3 sim_multiturn_credit.py --scenario masking
python3 sim_multiturn_credit.py --scenario tree
python3 sim_multiturn_credit.py --scenario prm
python3 sim_multiturn_credit.py --scenario gae
```
