# RL-00｜索引｜从 0 开始大模型后训练与 RL 系统：路线、章节与练习

> **定位**：把大模型后训练与强化学习系统从「跑通一个 demo 脚本」学到「算清每一字节显存与每一毫秒气泡、把百卡 GRPO / Agentic RL 稳定交付上线」。本页是 18 章的入口、四阶段路线图与全书练习索引。
>
> **阅读方式**：先读导读与路线图，再按自己的目标挑一条阅读主线；每读完一章，跑通对应目录的 CPU 模拟器与单元测试，并在 Colab 或本地验证正文里的表格数字。
>
> **配套代码**：全书配套代码位于 [zero-to-rl](../README.md)，共享硬件与模型基线集中在 [common/rl_specs.py](../common/rl_specs.py)。全部 18 套章节模拟器与 215 个章节单测（另含 `common/` 5 个共享基线单测，共 220 项）只依赖 Python 3.10+ 标准库，无 GPU 也能完整复算。

## 导读：先给结论

1. **后训练的第一笔账在显存分配与阶段切换，而不在损失公式**。从 SFT、LoRA、DPO 到 PPO 与 GRPO，静态模型副本数从 1 份跳到 4 份，BF16 参数加 FP32 AdamW 优化器状态占 16 字节/参数；算不清 Actor、Critic、Reference 与 Reward 四路显存如何在共置与分离模式间腾挪，集群从第一步就会 OOM 或大面积空转。
2. **RL 训练的耗时大头落在 Rollout 长尾，而不在反向传播**。推理型模型在 RLVR 与多轮工具调用场景下，单批轨迹长度呈重尾幂律分布；同步步进里最慢的 5% 长轨迹会拖住整批 GPU 等待，气泡占比轻松超过 40%，必须靠连续批处理、部分回放或异步 Off-policy 把长尾消化掉。
3. **GRPO / DAPO 省掉 Critic 只是起点，真正的工程战场在权重同步与重分片**。训练侧常采用 FSDP2 或 Megatron 混合并行，推理侧 Rollout 引擎（vLLM / SGLang）却偏好小 TP 高吞吐布局；每一步参数更新后把几十 GB 权重安全、低抖动地广播并重映射到全部推理 worker，决定整条流水线的步进上限。
4. **Agentic RL 把瓶颈从 GPU 拉向 CPU 沙箱与多轮轨迹归因**。千并发代码执行或终端容器的冷启动延迟、超时隔离和轮级工具输出掩码，会让昂贵的 GPU 集群在等沙箱返回时彻底饿死；不把环境池容量账和多轮 Credit Assignment 一起设计，训练吞吐和最终指标会同时掉队。
5. **数值对齐与自动止损决定能不能从 8 卡走到 512 卡**。训练引擎与推理引擎之间哪怕微小的 BF16/FP8 logprob 漂移、长度奖励漏洞或策略熵崩塌，都会在几百步内毁掉整次百卡实验；把 KL 漂移、响应长度、熵监控与自动化回滚写进交付清单，才算真正跑完后训练全链路。

![十八章分四阶段，从单卡显存账走向五百卡 RL 集群](assets/00-index/fig-01.svg)

## 第 1 章：全书组织与四层架构

### 1.1 四个阶段与出口能力

十八章依次按「先算单卡基础账、再拆对齐算法、再解异构系统瓶颈、最后做 Agentic 实战与大规模交付」四个阶段排列，前一阶段的账本输出是后一阶段的输入：

| 阶段 | 章节 | 解决的核心问题 | 读完可交付的产物 |
|---|---|---|---|
| **基础** | RL-01 至 RL-03 | 算清 SFT、DPO、PPO、GRPO 的静态与动态显存，消除 Padding 浪费，选定 LoRA / QLoRA 秩与检查点策略 | 一份覆盖多模型与四档 GPU 的后训练显存账本与打包策略 |
| **算法** | RL-04 至 RL-07 | 掌握 DPO/IPO/SimPO、奖励模型与 RLVR 验证器、PPO + GAE 到 GRPO/Dr.GRPO/DAPO 的梯度性质与方差边界 | 一套可复现的偏好损失、优势估计与组采样裁剪仿真基准 |
| **系统** | RL-08 至 RL-13 | 拆解 verl/OpenRLHF/slime 控制面、共置 Sleep Mode 与分离配比、NCCL 权重同步、长尾气泡、异步 Off-policy 与混合并行重映射 | 一份写清卡池配比、权重同步耗时与并行映射的集群拓扑方案 |
| **实战** | RL-14 至 RL-18 | 扛住千并发 Agentic 沙箱、多轮工具 Credit Assignment、Reward Hacking 止损、8–512 卡集群成本核算与 12 类稳定性故障排查 | 一套可直接执行的 RL 训练容量预算表与上线排障清单 |

![后训练系统由四层协同，控制面决定 Rollout 与训练利用率](assets/00-index/fig-02.svg)

### 1.2 统一模型与硬件基线

为了让 18 章的显存、FLOPs、NCCL 通信与成本估算能够跨章对齐，全部模拟器共用 [common/rl_specs.py](../common/rl_specs.py) 中的 5 个代表性模型（Qwen3-8B、Qwen3.8-27B、Qwen3.5-35B-A3B、Llama-3-70B、DeepSeek-V3-671B）与 4 档硬件基线（RTX PRO 6000 96G、H100 SXM 80G、H200 SXM 141G、B200 SXM 180G）。

## 第 2 章：十八章完整清单

### 2.1 基础：显存、打包与参数高效微调

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [RL-01｜基础｜后训练账本：SFT、DPO、PPO 与 GRPO 的显存和算力全景](./01-posttrain-ledger.md) | 四种后训练范式各自要放几份模型、显存峰值卡在哪、FLOPs 和成本差几倍 | [01-posttrain-ledger](../01-posttrain-ledger) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/01-posttrain-ledger.ipynb) |
| [RL-02｜基础｜SFT 数据打包与损失掩码：序列拼接、Padding 浪费与 FlashAttention 变长掩码](./02-sft-packing-mask.md) | Padding 吞掉多少有效算力、FFD 打包与变长 attention 掩码如何避免跨样本串扰 | [02-sft-packing-mask](../02-sft-packing-mask) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/02-sft-packing-mask.ipynb) |
| [RL-03｜基础｜LoRA 与 QLoRA 显存账本：秩选择、NF4 反量化开销与梯度检查点取舍](./03-lora-qlora-ledger.md) | LoRA 到底省了哪几项显存、NF4 反量化带宽代价多大、何时选重算而非降秩 | [03-lora-qlora-ledger](../03-lora-qlora-ledger) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/03-lora-qlora-ledger.ipynb) |

### 2.2 算法：偏好对齐、可验证奖励与策略优化

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [RL-04｜算法｜偏好对齐与 DPO 家族：参考模型显存、长度偏置、IPO 与 SimPO 对照](./04-dpo-preference.md) | 参考模型离线缓存 logprob 省多少显存，DPO 长度偏置在 IPO / SimPO 中如何修正 | [04-dpo-preference](../04-dpo-preference) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/04-dpo-preference.ipynb) |
| [RL-05｜算法｜奖励模型与 RLVR 可验证奖励：标量打分、沙箱判定与吞吐瓶颈](./05-reward-verifier.md) | 神经网络 RM 与确定性规则、测试沙箱 RLVR 的噪声、延迟和吞吐边界分别在哪 | [05-reward-verifier](../05-reward-verifier) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/05-reward-verifier.ipynb) |
| [RL-06｜算法｜PPO 裁剪与广义优势估计：Actor、Critic、KL 惩罚与价值函数冷启动](./06-ppo-clip-gae.md) | GAE 的 $`\lambda/\gamma`$ 怎么折中方差与偏差，Critic 冷启动为何会把初期策略带偏 | [06-ppo-clip-gae](../06-ppo-clip-gae) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/06-ppo-clip-gae.ipynb) |
| [RL-07｜算法｜GRPO、Dr.GRPO 与 DAPO：去 Critic、组采样方差、Clip-Higher 与动态采样](./07-grpo-dapo.md) | 去 Critic 后组大小 $`G`$ 如何定，为何长度归一化和全对或全错组会拖慢收敛 | [07-grpo-dapo](../07-grpo-dapo) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/07-grpo-dapo.ipynb) |

### 2.3 系统：控制面、调度、权重同步与异步并行

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [RL-08｜系统｜RL 训练系统架构：verl、OpenRLHF 与 slime 的异构分离与控制面设计](./08-hybrid-engine-arch.md) | 单控制器混合引擎与多控制器 Ray 分离架构在通信、扩展性与排障上的分野 | [08-hybrid-engine-arch](../08-hybrid-engine-arch) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/08-hybrid-engine-arch.ipynb) |
| [RL-09｜系统｜共置与分离显存调度：Sleep Mode、参数卸载与卡池配比算账](./09-colocate-disagg.md) | 共置卸载与完全分离各自的切换耗时和空转比例，不同模型下 P/T 卡比怎么算 | [09-colocate-disagg](../09-colocate-disagg) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/09-colocate-disagg.ipynb) |
| [RL-10｜系统｜权重同步与 NCCL 广播账本：FSDP/Megatron 重分片到 vLLM/SGLang 推理引擎](./10-weight-sync.md) | 参数聚合、重分片与跨卡组 NCCL 广播各花多少毫秒，分桶流水线如何压低停顿 | [10-weight-sync](../10-weight-sync) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/10-weight-sync.ipynb) |
| [RL-11｜系统｜长尾 Rollout 气泡与连续批处理：样本长度幂律、部分回放与提前截断](./11-rollout-longtail.md) | 重尾长度分布为何吃掉近半算力，Partial Rollout 与动态长度预算如何填平气泡 | [11-rollout-longtail](../11-rollout-longtail) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/11-rollout-longtail.ipynb) |
| [RL-12｜系统｜异步 Off-policy RL 系统：训练与生成解耦、策略滞后与重要性采样修正](./12-async-offpolicy.md) | 最大容忍 staleness 步数怎么算，截断重要性采样如何稳住异步吞吐红利 | [12-async-offpolicy](../12-async-offpolicy) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/12-async-offpolicy.ipynb) |
| [RL-13｜系统｜FSDP2 与 Megatron 混合并行：Actor 训练切分与 Rollout 推理切分的重映射代价](./13-hybrid-parallel.md) | 稠密与 MoE 模型在训练 TP/PP/EP/FSDP 与推理 TP 切换时的显存峰值与通信账 | [13-hybrid-parallel](../13-hybrid-parallel) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/13-hybrid-parallel.ipynb) |

### 2.4 实战：Agentic RL、止损、成本与交付

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [RL-14｜实战｜Agentic RL 沙箱并发调度：容器冷启动、工具超时与千并发环境池容量账](./14-agentic-rl-sandbox.md) | 预热池、僵尸超时回收与 CPU/内存配比如何避免千并发沙箱把 GPU 拖到饥饿 | [14-agentic-rl-sandbox](../14-agentic-rl-sandbox) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/14-agentic-rl-sandbox.ipynb) |
| [RL-15｜实战｜多轮工具轨迹的 Credit Assignment：轮级掩码、分支树采样与过程奖励](./15-multiturn-credit.md) | 工具输出为何必须进 loss mask，分支树共享前缀如何降低多轮方差与采样成本 | [15-multiturn-credit](../15-multiturn-credit) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/15-multiturn-credit.ipynb) |
| [RL-16｜实战｜Reward Hacking 与策略坍塌检测：KL 漂移、长度爆炸、熵崩塌与自动止损](./16-reward-hacking.md) | 怎样在指标造假前从熵、长度分布与 KL 散度抓出坍塌苗头并触发自动回滚 | [16-reward-hacking](../16-reward-hacking) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/16-reward-hacking.ipynb) |
| [RL-17｜实战｜端到端 RL 集群容量与成本账：从 8 卡实验到 512 卡推理型大模型上线](./17-cluster-capacity.md) | 按目标有效轨迹数反推 GPU 卡数、卡型选择与每百万推理 token 的真实美元成本 | [17-cluster-capacity](../17-cluster-capacity) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/17-cluster-capacity.ipynb) |
| [RL-18｜实战｜训练稳定性排查与交付清单：数值精度对齐、确定性复现与 12 类高频故障](./18-stability-delivery.md) | 训练与推理引擎 logprob 偏差如何量化定位，百卡 RL 上线前逐项核对哪 12 件事 | [18-stability-delivery](../18-stability-delivery) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/18-stability-delivery.ipynb) |

## 第 3 章：按角色挑阅读主线

- **算法工程师（首次把 SFT / DPO 升级到 GRPO / DAPO）**：先读 `01 → 04 → 05 → 06 → 07`，再补 `15 → 16`，重点掌握组采样方差、奖励噪声与防坍塌监控。
- **Infra / 训练系统工程师（拉满百卡 RL 利用率）**：先读 `01 → 08 → 09 → 10 → 11 → 12 → 13`，再看 `17 → 18`，重点抓共置与分离配比、权重同步、长尾气泡和精度对齐。
- **Agent 平台与环境工程师（搭建多轮工具与代码执行 RL）**：主读 `05 → 11 → 14 → 15 → 16`，重点解决千并发沙箱供给、多轮掩码与长尾超时治理。

---

[开始阅读第 1 章：后训练账本](./01-posttrain-ledger.md)
