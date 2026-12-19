# RL-13: FSDP2 & Megatron Hybrid Parallelism & Resharding

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/13-hybrid-parallel.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

CPU-runnable simulator and unit tests for 5D hybrid parallelism memory walls, FSDP2 vs Megatron training step efficiency, cross-layout Actor-to-Rollout resharding latency, and large MoE EP remapping.

## 文件 Files

| 文件 File | 环境 Env | 说明 Description |
|---|---|---|
| `sim_parallel.py` | CPU（Python 3.10+） | Actor training memory wall (weights/AdamW/activations/CP/PP), FSDP2 vs Megatron trade-off, 6-pair resharding ledger, and 671B MoE 5D parallelism |
| `test_parallel.py` | CPU（Python 3.10+） | 12 unit tests covering divisibility, OOM thresholds, PP bubble formula, aligned vs misaligned reshard cost, and MoE EP remap (`pytest` or `unittest`) |

## 运行 Running

```bash
# Run all 4 scenarios
python3 sim_parallel.py --scenario all

# Individual scenarios
python3 sim_parallel.py --scenario mem_wall
python3 sim_parallel.py --scenario fsdp2_vs_megatron
python3 sim_parallel.py --scenario reshard_matrix
python3 sim_parallel.py --scenario moe_5d

# Unit tests
python3 -m unittest test_parallel.py
# or: pytest -q test_parallel.py
```
