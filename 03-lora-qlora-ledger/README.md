# 03-lora-qlora-ledger

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/03-lora-qlora-ledger.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

RL-03 LoRA 与 QLoRA 显存账本配套代码。基于 `common/rl_specs.py` 精确计算不同秩（`r=8..256`）与目标线性层（`attn_qv`、`attn_qkv_o`、`all_linear`）的可训练参数量与 MoE 专家膨胀陷阱，核算 NF4（4.50 bit）与双重量化（4.127 bit）静态显存压缩、无重算/选择性重算/全层梯度检查点下的 2 次与 3 次反量化耗时，以及四款 GPU 单卡装配矩阵与百万词元训练单价。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_lora.py` | CPU | 秩与目标层扫描、NF4 反量化步时拆解、三档重算权衡、四卡单机装配与成本矩阵 | 第 1、2、4、5 章 |
| `test_lora.py` | CPU | 11 个单元测试（NF4/DQ 位宽、70B 压缩比、MoE 专家膨胀、3 次反量化、单卡 H100 装 70B QLoRA） | 全章 |

## 运行

```bash
cd zero-to-rl/03-lora-qlora-ledger
python3 -m unittest test_lora.py -v
python3 sim_lora.py --scenario all
python3 sim_lora.py --scenario rank_sweep --model llama3-70b
python3 sim_lora.py --scenario qlora_overhead --model qwen3.8-27b --gpu h100-80g
python3 sim_lora.py --scenario checkpoint --model qwen3.8-27b --gpu h100-80g
python3 sim_lora.py --scenario fit_matrix
```
