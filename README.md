# 从 0 开始大模型后训练与 RL 系统（zero-to-rl）

[![CI](https://github.com/zyaochen/zero-to-rl/actions/workflows/check.yml/badge.svg)](https://github.com/zyaochen/zero-to-rl/actions/workflows/check.yml)
[![Pages](https://github.com/zyaochen/zero-to-rl/actions/workflows/pages.yml/badge.svg)](https://github.com/zyaochen/zero-to-rl/actions/workflows/pages.yml)

在线阅读：[https://zyaochen.github.io/zero-to-rl/](https://zyaochen.github.io/zero-to-rl/)，全站索引：[zyaochen.github.io](https://zyaochen.github.io/)

## 这套书讲什么

把大模型后训练与强化学习系统从「单卡跑通 SFT/LoRA」拆解到「百卡稳定跑完 GRPO / DAPO 与 Agentic RL」。全书 18 章，按 **基础、算法、系统、实战** 四个阶段推进，每章都把显存账、通信账、气泡账和成本账落成零依赖 Python CPU 模拟器与严格单元测试，没有 GPU 也能复算正文里的每一张对照表。

## 30 秒试一下

```bash
git clone https://github.com/zyaochen/zero-to-rl.git
cd zero-to-rl/01-posttrain-ledger
python3 sim_ledger.py --scenario all
```

或者直接点任一章的 Colab 徽章，在浏览器 CPU 运行时里跑通全部单元测试与仿真命令。

## 十八章目录

| 章 | 阶段 | 主题 | 书稿 | 代码与单测 | Colab |
|---|---|---|---|---|---|
| 01 | 基础 | 后训练账本：SFT、DPO、PPO 与 GRPO 显存和算力全景 | [RL-01](book/01-posttrain-ledger.md) | [01-posttrain-ledger/](01-posttrain-ledger/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/01-posttrain-ledger.ipynb) |
| 02 | 基础 | SFT 数据打包与损失掩码：Padding 浪费与变长掩码 | [RL-02](book/02-sft-packing-mask.md) | [02-sft-packing-mask/](02-sft-packing-mask/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/02-sft-packing-mask.ipynb) |
| 03 | 基础 | LoRA 与 QLoRA 显存账本：秩选择与 NF4 反量化 | [RL-03](book/03-lora-qlora-ledger.md) | [03-lora-qlora-ledger/](03-lora-qlora-ledger/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/03-lora-qlora-ledger.ipynb) |
| 04 | 算法 | 偏好对齐与 DPO 家族：参考模型、IPO 与 SimPO | [RL-04](book/04-dpo-preference.md) | [04-dpo-preference/](04-dpo-preference/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/04-dpo-preference.ipynb) |
| 05 | 算法 | 奖励模型与 RLVR 可验证奖励：打分与沙箱瓶颈 | [RL-05](book/05-reward-verifier.md) | [05-reward-verifier/](05-reward-verifier/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/05-reward-verifier.ipynb) |
| 06 | 算法 | PPO 裁剪与广义优势估计：Critic 与价值冷启动 | [RL-06](book/06-ppo-clip-gae.md) | [06-ppo-clip-gae/](06-ppo-clip-gae/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/06-ppo-clip-gae.ipynb) |
| 07 | 算法 | GRPO、Dr.GRPO 与 DAPO：去 Critic 与动态采样 | [RL-07](book/07-grpo-dapo.md) | [07-grpo-dapo/](07-grpo-dapo/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/07-grpo-dapo.ipynb) |
| 08 | 系统 | RL 训练系统架构：verl、OpenRLHF 与 slime 控制面 | [RL-08](book/08-hybrid-engine-arch.md) | [08-hybrid-engine-arch/](08-hybrid-engine-arch/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/08-hybrid-engine-arch.ipynb) |
| 09 | 系统 | 共置与分离显存调度：Sleep Mode 与卡池配比 | [RL-09](book/09-colocate-disagg.md) | [09-colocate-disagg/](09-colocate-disagg/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/09-colocate-disagg.ipynb) |
| 10 | 系统 | 权重同步与 NCCL 广播账本：重分片到推理引擎 | [RL-10](book/10-weight-sync.md) | [10-weight-sync/](10-weight-sync/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/10-weight-sync.ipynb) |
| 11 | 系统 | 长尾 Rollout 气泡与连续批处理：幂律与部分回放 | [RL-11](book/11-rollout-longtail.md) | [11-rollout-longtail/](11-rollout-longtail/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/11-rollout-longtail.ipynb) |
| 12 | 系统 | 异步 Off-policy RL：解耦、滞后与重要性采样修正 | [RL-12](book/12-async-offpolicy.md) | [12-async-offpolicy/](12-async-offpolicy/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/12-async-offpolicy.ipynb) |
| 13 | 系统 | FSDP2 与 Megatron 混合并行：训练与推理重映射 | [RL-13](book/13-hybrid-parallel.md) | [13-hybrid-parallel/](13-hybrid-parallel/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/13-hybrid-parallel.ipynb) |
| 14 | 实战 | Agentic RL 沙箱并发调度：冷启动与千并发环境池 | [RL-14](book/14-agentic-rl-sandbox.md) | [14-agentic-rl-sandbox/](14-agentic-rl-sandbox/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/14-agentic-rl-sandbox.ipynb) |
| 15 | 实战 | 多轮工具轨迹 Credit Assignment：掩码与分支树 | [RL-15](book/15-multiturn-credit.md) | [15-multiturn-credit/](15-multiturn-credit/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/15-multiturn-credit.ipynb) |
| 16 | 实战 | Reward Hacking 与策略坍塌检测：KL、长度与熵止损 | [RL-16](book/16-reward-hacking.md) | [16-reward-hacking/](16-reward-hacking/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/16-reward-hacking.ipynb) |
| 17 | 实战 | 端到端 RL 集群容量与成本账：8 卡到 512 卡算账 | [RL-17](book/17-cluster-capacity.md) | [17-cluster-capacity/](17-cluster-capacity/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/17-cluster-capacity.ipynb) |
| 18 | 实战 | 训练稳定性排查与交付清单：精度对齐与 12 类故障 | [RL-18](book/18-stability-delivery.md) | [18-stability-delivery/](18-stability-delivery/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/18-stability-delivery.ipynb) |

## 本地运行全部检查

```bash
ruff check common tools docs-site [0-9][0-9]-*
python3 -m unittest discover -s docs-site
python3 -m unittest discover -s tools
for t in common/test_*.py [0-9][0-9]-*/test_*.py; do (cd "$(dirname "$t")" && pytest -q "$(basename "$t")"); done
python3 tools/check_book.py --all
python3 tools/check_style.py --all
```

## 限制

- 本仓库的 `sim_*.py` 是纯 Python 标准库的机制与账本模拟器，用来对齐显存、带宽、气泡和成本量级，不是可直接替代 verl / OpenRLHF / slime 的训练框架。
- 模型与硬件参数集中在 `common/rl_specs.py`（核对于 2026 年底主流公开规格），真实集群在不同 NCCL 拓扑、内核版本和负载分布下的绝对耗时需要以实机 profile 为准。
- Colab notebook 仅包含可在默认 CPU 运行时执行的单元测试与仿真命令，不包含需要多卡 GPU 集群的训练启动脚本。

## 许可

MIT License，详见 [LICENSE](LICENSE)。
