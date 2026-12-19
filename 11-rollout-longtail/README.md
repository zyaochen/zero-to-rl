# RL-11: Long-Tail Rollout Bubbles & Continuous Batching

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/11-rollout-longtail.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

CPU-runnable simulator and unit tests for heavy-tail rollout length amplification, synchronous drain throughput collapse, partial rollout vs truncation/oversampling, and multi-replica straggler skew.

## 文件 Files

| 文件 File | 环境 Env | 说明 Description |
|---|---|---|
| `sim_rollout_tail.py` | CPU（Python 3.10+） | Truncated Lomax length generator, roofline decode drain trace, 4 tail-mitigation strategies, and static vs dynamic replica pull queue |
| `test_rollout_tail.py` | CPU（Python 3.10+） | 12 unit tests covering heavy-tail quantiles, extreme-value amplification, drain collapse, and strategy trade-offs (`pytest` or `unittest`) |

## 运行 Running

```bash
# Run all 4 scenarios
python3 sim_rollout_tail.py --scenario all

# Individual scenarios
python3 sim_rollout_tail.py --scenario tail_stats
python3 sim_rollout_tail.py --scenario drain_bubble
python3 sim_rollout_tail.py --scenario strategies
python3 sim_rollout_tail.py --scenario replica_imbalance

# Unit tests
python3 -m unittest test_rollout_tail.py
# or: pytest -q test_rollout_tail.py
```
