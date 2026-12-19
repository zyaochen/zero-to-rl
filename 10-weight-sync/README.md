# RL-10: Weight Synchronization & NCCL Broadcast Ledger

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/10-weight-sync.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

CPU-runnable simulator and unit tests for Actor-to-Rollout weight synchronization across FSDP2 / Megatron training engines and vLLM / SGLang inference engines.

## 文件 Files

| 文件 File | 环境 Env | 说明 Description |
|---|---|---|
| `sim_weight_sync.py` | CPU（Python 3.10+） | Three-phase weight sync ledger: payload (BF16/FP8/LoRA, Dense vs MoE), 4 transport paths, bucketed overlap sweep, and RL step budget sensitivity |
| `test_weight_sync.py` | CPU（Python 3.10+） | 12 unit tests covering MoE full-parameter sync, overlap physical bounds, peak buffer scaling, and transport ordering (`pytest` or `unittest`) |

## 运行 Running

```bash
# Run all 4 scenarios
python3 sim_weight_sync.py --scenario all

# Individual scenarios
python3 sim_weight_sync.py --scenario payload
python3 sim_weight_sync.py --scenario topology
python3 sim_weight_sync.py --scenario bucket
python3 sim_weight_sync.py --scenario step_budget

# Unit tests
python3 -m unittest test_weight_sync.py
# or: pytest -q test_weight_sync.py
```
