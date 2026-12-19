# 02-sft-packing-mask

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/02-sft-packing-mask.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

RL-02 SFT 数据打包与损失掩码配套代码。基于确定性重尾指令语料（4,000 条样本），定量对比 Static Max-Pad、Dynamic Batch-Pad、Sorted Bucketing 与 BFD 装箱的有效词元占比，核算顺序贪心、FFD 与 BFD 在 4k/8k/16k 窗口下的填充率，对比 2D 掩码与 FlashAttention `cu_seqlens` 变长接口的显存及注意力算力，并量化梯度累积中微批均值与全局词元归一化的权重偏差。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_packing.py` | CPU | Padding 浪费、三类装箱算法、2D 掩码与变长注意力账、梯度累积损失权重偏差 | 第 1、2、4、5 章 |
| `test_packing.py` | CPU | 11 个单元测试（分布重尾验证、装箱无损守恒、cu_seqlens 重置、2D 平方显存、16 倍权重偏差等） | 全章 |

## 运行

```bash
cd zero-to-rl/02-sft-packing-mask
python3 -m unittest test_packing.py -v
python3 sim_packing.py --scenario all
python3 sim_packing.py --scenario padding --pack-len 8192 --batch-size 16
python3 sim_packing.py --scenario packing
python3 sim_packing.py --scenario attn_cost --model qwen3-8b
python3 sim_packing.py --scenario loss_bias
```
