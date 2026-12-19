# RL-12: Asynchronous Off-Policy RL Systems

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/12-async-offpolicy.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

CPU-runnable simulator and unit tests for decoupled Rollout/Trainer GPU pools, policy staleness vs Kish ESS collapse, off-policy importance sampling estimators, and staleness-cap goodput optimization.

## 文件 Files

| 文件 File | 环境 Env | 说明 Description |
|---|---|---|
| `sim_async_rl.py` | CPU（Python 3.10+） | Producer-consumer pool split model, token vs sequence ESS decay under staleness, 4 IS estimators (Naive/PPO/DAPO/V-trace), and staleness cap sweep |
| `test_async_rl.py` | CPU（Python 3.10+） | 12 unit tests covering throughput bounds, ESS monotonicity, IS variance reduction, and interior goodput peak (`pytest` or `unittest`) |

## 运行 Running

```bash
# Run all 4 scenarios
python3 sim_async_rl.py --scenario all

# Individual scenarios
python3 sim_async_rl.py --scenario split_balance
python3 sim_async_rl.py --scenario staleness_ess
python3 sim_async_rl.py --scenario is_correction
python3 sim_async_rl.py --scenario staleness_control

# Unit tests
python3 -m unittest test_async_rl.py
# or: pytest -q test_async_rl.py
```
