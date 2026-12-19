# RL-08｜系统｜RL 训练系统架构：verl、OpenRLHF 与 slime 的异构分离与控制面设计

> **本篇解决什么问题**：大模型在线 RL 把两个硬件瓶颈截然相反的工作负载硬生生焊在了同一个训练步里——Rollout 生成是受 HBM 带宽约束的自回归 Decode 推理，Actor 更新是受 Tensor Core 算力约束的稠密前向反向训练。用纯训练框架跑生成会慢五到十倍，把推理与训练粗暴拼在一起又会撞上跨池空等气泡、权重重切分与控制面序列化墙。本篇拆解现代 RL 系统的四层解耦架构，对比 verl（HybridFlow 单控制器共置）、OpenRLHF（Ray Actor 同步分离）与 slime（异步轨迹缓冲分离）在 64 到 512 卡规模下的真实吞吐、利用率、策略滞后有效样本比（ESS）与控制面扩展曲线。读完后能够为具体模型尺寸与响应长度选定系统架构，并识别隐蔽的跨池气泡与控制器瓶颈。
>
> **阅读地图**：第 1 章用四阶段时间账定位为什么 Rollout 成为压倒性瓶颈；第 2 章建立单步耗时解析模型、有界异步离策略下的重要性方差与 ESS 公式，以及控制面通信复杂度；第 3 章深入对比 verl、OpenRLHF 与 slime 的控制面、数据面与并行切分设计；第 4 章通过纯 CPU 模拟器 [`../08-hybrid-engine-arch/sim_arch.py`](../08-hybrid-engine-arch/sim_arch.py) 复现四组量化账本；第 5 章提供系统排障与吞吐诊断手册；第 6 章提供核对清单与练习题。
>
> **配套代码与练习**：代码位于 [`../08-hybrid-engine-arch/`](../08-hybrid-engine-arch/)，包含 [`sim_arch.py`](../08-hybrid-engine-arch/sim_arch.py) 与 10 项单元测试 [`test_arch.py`](../08-hybrid-engine-arch/test_arch.py)，零第三方依赖，可直接在 [Colab 练习本](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/08-hybrid-engine-arch.ipynb) 中运行。

**主线衔接**：上一篇 [RL-07｜算法｜GRPO、Dr.GRPO 与 DAPO](./07-grpo-dapo.md) 确立了「去 Critic、大组采样（$`G = 8 \sim 16`$）、长思维链（8k 到 16k）」的现代推理 RL 算法范式。从本篇开始进入**系统篇**：同样跑一轮 DAPO，系统架构选对了，64 张 H100 跑出 90.7% 有效利用率；系统架构选错了，一半 GPU 都在同步屏障前干等。下一篇 [RL-09｜系统｜共置与分离显存调度](./09-colocate-disagg.md) 将沿着本篇的拓扑分水岭下钻到单卡显存池、Sleep Mode 物理页卸载与卡池配比美元成本账。

## 导读：五条量化结论

- **响应长度拉升到 16k 后，Rollout 独自吞掉 82.4% 的单步墙钟时间**。在 64 张 H100 上跑 Qwen3-8B（$`B = 512, G = 8`$），回复长度为 2k 时 Rollout 耗时 53.6 秒（占 52.2%）；拉长到 8k 时升至 388.3 秒（占 73.3%）；拉长到 16k 时暴增至 1,240.7 秒（总步时 1,505.1 秒，占比 82.4%）。
- **MoE 模型在长推理 RL 下的总步时比同总参稠密模型快两倍以上**。在 64 张 H100 上，激活参数仅 3B 的 Qwen3.5-35B-A3B 跑 8k 回复单步总耗时仅 252.6 秒，不到激活 27B 的稠密模型 Qwen3.8-27B 跑 4k 回复（574.4 秒）的一半，但 Rollout 占比反而进一步推高到 78.1%。
- **无流水重叠的纯同步分离是长推理场景下最差的拓扑，利用率暴跌至 43.7%**。同样面对 64 卡 Qwen3-8B 16k 推理，verl 全共置单步耗时 1,507.1 秒（696 tok/s/GPU，利用率 78.3%）；OpenRLHF 同步分离（48 生成卡 + 16 训练卡）因两池轮流干等，步时拉长到 2,704.1 秒（388 tok/s/GPU）；而 slime 异步缓冲分离通过连续采样与双池重叠，把步时压到 1,300.8 秒（806 tok/s/GPU，利用率 90.7%）。
- **单步有界异步（$`k = 1`$）是吞吐与统计健康的最佳甜点，过度滞后（$`k = 4`$）会让有效样本比腰斩**。从严格同步 $`k = 0`$ 切到 $`k = 1`$，单步耗时从 80.2 秒骤降至 42.9 秒（吞吐翻升 87% 至 6,118 tok/s/GPU），空闲气泡从 42.6% 砍到 25.3%，同时有效样本比（ESS）仍守住 82.2%；若放纵滞后扩到 $`k = 4`$，吞吐仅多涨 10.8%，ESS 却崩塌至 47.1%。
- **把张量留在 SPMD Worker 组内可将 512 卡控制面开销压缩 205.8 倍**。如果误让单个 Ray Driver 进程经手全部 GPU 的中间张量流转，512 卡集群每步控制面序列化耗时高达 62.19 秒、占用 358.4 GiB 宿主机内存（直接 OOM）；改用纯元数据 RPC 调度后，512 卡控制面仅需 0.302 秒与 1.02 GiB 内存。

![响应拉长至 16k 后 Rollout 占单步耗时 82.4% 成主瓶颈](assets/08-hybrid-engine-arch/fig-01.svg)

## 第 1 章 异构负载冲突：推理吃带宽、训练吃算力

预训练与 SFT 系统只有一种执行模式：所有 GPU 运行完全相同的稠密前向反向计算（FSDP 或 Megatron 3D 并行），计算密度极高，算术强度动辄超过 300 FLOP/B，很容易把 H100 的 989 TFLOPS BF16 算力跑到 45% 到 55% MFU。

在线 RL 把这个单一稳态彻底撕裂了。一个标准的 GRPO 或 PPO 训练步包含四个物理特性完全迥异的阶段：

1. **Rollout 自回归采样**：每生成一个新 Token 都要把整份模型活跃权重以及当前并发批次的全部 KV Cache 从 HBM 搬进片上 SRAM，而每次只做极少量乘加运算，属于典型的 **HBM 带宽受限（Memory-Bandwidth Bound）** 负载。更致命的是，同一批里不同题目的思考长度呈现严重的重尾分布（P99 往往是 P50 的 3 到 4 倍），在同步屏障下，99% 早已写完的序列对应的 GPU 槽位只能干等着那几条 16k 长度的「慢尾序列」收尾。
2. **Ref 与 Old Logprob 前向重算**：拿到完整序列后，对整条 `[Prompt + Response]` 做一次并行 Prefill 式前向计算，属于高度 **Tensor Core 算力受限（Compute Bound）** 负载，MFU 可轻松达到 48% 以上。
3. **Verifier 判定**：若为 CPU 数学规则或代码沙箱，消耗的是外部 CPU 核与隔离容器队列，不碰 GPU 算力，但慢尾超时会反向拖慢 GPU 同步屏障（见 [RL-05](./05-reward-verifier.md)）。
4. **Actor 策略更新**：与 SFT 相同的完整前向 + 激活重计算 + 反向传播 + 梯度归约 + AdamW 优化器更新，属于 **算力与集合通信双受限** 负载，且要求高张量并行或流水并行来容纳 16 B/参数的静态状态。

这种异构冲突直接带来了**最优并行策略错配（Parallelism Mismatch）**：在训练阶段，70B 模型通常需要 `TP=4, PP=2, DP=8` 甚至全量 ZeRO-3 才能放进显存；而在 Rollout 阶段，推理引擎（vLLM 与 SGLang）不需要梯度和优化器，把同一个 70B 模型切为 `TP=4, PP=1, DP=16`（无流水线气泡、开满 CUDA Graph 与连续批处理）才是吞吐最高形态。如果勉强沿用训练并行配置去跑生成，推理速度会暴跌；如果拆成两个独立引擎分别持有最优并行形态，就必须解决两大系统难题：**它们占用的 GPU 是分时共置还是空间分离？以及每次 Actor 更新权重后，如何以秒级代价把新参数重切分并同步给推理引擎？**

![现代 RL 训练系统将控制面、调度层与双执行引擎解耦](assets/08-hybrid-engine-arch/fig-02.svg)

## 第 2 章 量化建模：四阶段步时、异步 ESS 与控制面扩展

### 2.1 四阶段单步时间账与 Rollout 带宽上限

记总 GPU 数为 $`N`$，Rollout 推理副本的张量并行度为 $`\text{TP}_{\text{gen}}`$，则全集群并发副本数为 $`R = N / \text{TP}_{\text{gen}}`$。单步总轨迹数 $`S = B \cdot G`$ 均匀分摊到各副本，每副本按最大并发批 $`b_{\text{conc}}`$ 分 $`W = (S / R) / b_{\text{conc}}`$ 个波次完成。在每个 Decode 步，单张推理卡必须从 HBM 读取两块数据——活跃权重分片与当前并发序列的平均 KV Cache：

$$
t_{\text{decode}} = \frac{\dfrac{M_{\text{active\_weight}}}{\text{TP}_{\text{gen}}} + \dfrac{b_{\text{conc}} \cdot \bar{L}_{\text{ctx}} \cdot \text{KV}_{\text{tok}}}{\text{TP}_{\text{gen}}}}{\text{BW}_{\text{HBM}} \cdot \eta_{\text{bw}}}
$$

其中 $`\bar{L}_{\text{ctx}} = L_{\text{prompt}} + \frac{1}{2} L_{\text{resp}}`$，$`\eta_{\text{bw}} \approx 0.55`$ 为实际有效 HBM 带宽利用率。计入同步波次下的长尾偏斜因子 $`\kappa_{\text{tail}} \ge 1`$（例如 1.35），单步 Rollout 耗时与后三个计算阶段之和构成完整时间账：

$$
T_{\text{step}} = \underbrace{W \cdot L_{\text{resp}} \cdot t_{\text{decode}} \cdot \kappa_{\text{tail}}}_{T_{\text{rollout}}} + \underbrace{\frac{4 N_{\text{active}} \cdot T_{\text{tok}}}{N \cdot F_{\text{BF16}} \cdot \eta_{\text{fwd}}}}_{T_{\text{logprob}}} + T_{\text{verify}} + \underbrace{\frac{8 N_{\text{active}} \cdot T_{\text{tok}}}{N \cdot F_{\text{BF16}} \cdot \eta_{\text{train}}}}_{T_{\text{train}}} + T_{\text{sync}}
$$

注意 $`T_{\text{rollout}}`$ 与响应长度 $`L_{\text{resp}}`$ 呈现**超线性增长**：长度翻倍不仅让 Decode 步数 $`L_{\text{resp}}`$ 翻倍，还让平均上下文 $`\bar{L}_{\text{ctx}}`$ 同步膨胀、KV 读流量翻倍，从而把长思维链（8k 到 16k）的 Rollout 耗时推升到 73% 到 82% 以上；而 $`T_{\text{logprob}}`$ 与 $`T_{\text{train}}`$ 仅随总 Token 数近似线性增长。这一不对称性正是长推理系统必须围绕 Rollout 做全局架构重构的物理根源。

### 2.2 有界异步离策略的方差与有效样本比（ESS）

同步架构的硬伤在于，只要单步内有一条轨迹迟迟不输出 `<eos>`，全集群的推理卡与训练卡都会撞上全局同步屏障，产生 30% 到 45% 的尾气泡。异步架构（如 slime、AReaL 与部分离策略流水线）把生成池与训练池用先进先出（FIFO）轨迹队列解耦：生成池持续连续批处理吐出完成的轨迹，每条做完立刻补充新题（彻底消除波次尾气泡，$`\kappa_{\text{tail}}`$ 从 1.35 压低到 1.06），训练池则独立消费队列并周期性向生成池推送新权重。

解耦换来吞吐飙升，代价是**策略滞后（Policy Staleness）**：训练池消费到的轨迹可能来自 $`k`$ 步之前的旧策略 $`\pi_{\theta_{t-k}}`$，而不是当前最新策略 $`\pi_{\theta_t}`$。在重要性采样修正下，新旧策略概率比 $`\rho = \pi_{\theta_t}(y|x) / \pi_{\theta_{t-k}}(y|x)`$ 的对数方差近似随平均滞后步数 $`\bar{\tau}`$ 与单步 KL 步长线性累积：

$$
\sigma_{\log \rho}^2 \approx 2\,\bar{\tau} \cdot c_{\text{seq}} \cdot D_{\text{KL}}^{\text{step}}, \qquad \operatorname{Var}(\rho) = e^{\sigma_{\log \rho}^2} - 1
$$

依据 Kish 有效样本量定义，离策略批次的**有效样本比**（Effective Sample Size Ratio，简称 ESS）为：

$$
\text{ESS\%} = \frac{1}{1 + \operatorname{Var}(\rho)} = e^{-\sigma_{\log \rho}^2}
$$

当最大滞后控制在 $`k = 1`$（即 One-Step Off-Policy，生成池只落后训练池最多 1 个参数版本）时，气泡大幅下降而 ESS 依然保持在 82.2% 的健康区；一旦允许滞后无限堆积到 $`k = 4`$，重要性比率方差激增至 1.123，超过一半样本的统计信息量因分布失配而失效（ESS 跌至 47.1%），不仅拖慢收敛，还容易诱发梯度爆炸。因此现代生产系统一律强调**有界异步**（Bounded Staleness，$`k \le 1 \sim 2`$）：轨迹队列一旦积压超过 $`k`$ 个版本，立刻对旧版本轨迹触发丢弃或背压限流。

### 2.3 控制面与数据面分离的扩展复杂度

在分布式 RL 框架里，控制面负责编排「先调 Rollout、再调 Verifier、再算 GAE、再调 Actor Train」的有向无环图（DAG），数据面负责在 GPU 之间搬运上百 GB 的 Token ID、注意力掩码、对数概率与优势张量。

如果系统设计把控制面和数据面混为一谈——即让单个 Python Driver 进程先通过 `ray.get()` 把全集群 $`N`$ 张卡的中间张量收集到主节点内存拼接、再通过 `ray.put()` 分发给下一阶段，那么每步穿过 Driver 网卡与 Ray Plasma Store 的数据量与集群规模 $`N`$ 成线性正比 $`O(N \cdot B_{\text{gpu}})`$。当 $`N`$ 从 8 卡扩到 512 卡时，单主节点内存瞬间突破 350 GiB 触发 OOM，序列化耗时飙升到 62 秒以上。

正确的设计（如 verl 的 HybridFlow 单控制器 + SPMD WorkerGroup）严格执行**控制流集中、数据流去中心化**：Driver 进程只维护几 KB 的逻辑分片元数据与 Ray ObjectRef 句柄，通过并行 RPC 下发方法名与批次索引；真正的张量永远留在各自 GPU Worker 节点内，跨阶段的数据重排与权重同步全部由 Worker 组内部直接走 NVLink 与 InfiniBand NCCL 集合通信完成。如此一来，控制面开销压缩到 $`O(\log N)`$ 级毫秒延迟，512 卡下依然稳定在 0.30 秒与 1.02 GiB 内存以内。

## 第 3 章 三大开源框架深拆：verl、OpenRLHF 与 slime

当前开源大模型 RL 生态形成了三种极具代表性的架构路线，各自对应不同的控制面范式、资源部署形态与同步策略。

![verl、OpenRLHF 与 slime 围绕共置重切与异步解耦分道扬镳](assets/08-hybrid-engine-arch/fig-03.svg)

### 3.1 verl（HybridFlow）：单控制器编排与 3D-HybridEngine 共置重切

verl（源自字节研究团队公开的 HybridFlow 论文，由开源社区广泛维护）的核心突破在于将「算法编写的灵活性」与「底层并行的高性能」解耦，提出**单控制器（Single-Controller）+ 多控制器（Multi-Controller）混合编程模型**：

- **控制面**：用户在一个普通 Python 主进程里像写单机代码一样顺序调用 `rollout_wg.generate_sequences()`、`ref_wg.compute_ref_log_prob()`、`actor_wg.update_actor()`。底层借助装饰器（如 `@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)`）自动把数据协议切片分发到 SPMD Worker 组，既保留了极高的算法可读性（改一个 GRPO 或 DAPO 变体只需改几十行 Python），又彻底避免了 Driver 经手大张量。
- **执行面（3D-HybridEngine）**：verl 默认推崇**全卡共置（Colocate）**——所有 GPU 在 Rollout 阶段全部切为高吞吐推理引擎（vLLM 或 SGLang），在 Train 阶段全部切为 FSDP 或 Megatron 训练引擎。针对前文提到的并行策略错配，3D-HybridEngine 在同一组 GPU 上实现零冗余的就地权重重切分（Resharding）：训练结束时，各张卡直接通过机内高速 NVLink 执行微组 `AllGather`，在几秒内把 ZeRO-3 或 Megatron 切分的权重原位重组为推理引擎所需的张量并行布局，无需额外开辟独立卡池，也天然保持 0 步滞后的严格同策略（On-Policy）特性。

### 3.2 OpenRLHF：多 Ray Actor 分离池与清晰模块化

OpenRLHF 是早期将 Ray、vLLM、DeepSpeed ZeRO-3 整合进大规模 RLHF 的标杆框架。它的默认设计更偏向**多控制器 Ray Actor 空间分离**：

- **卡池隔离**：通过 Ray PlacementGroup 把集群显式划分为独立的 `vLLMEngine` 池、`Actor` 训练池、`Critic` 池、`Reference` 池与 `Reward` 池。由于推理与训练各自独占物理 GPU，框架完全不需要在单卡上折腾复杂的显存卸载与虚拟内存回收，工程稳定性与模块解耦度极高，且支持异构硬件混部（例如用高带宽推理卡跑 Rollout，用大显存算力卡跑 Train）。
- **同步屏障短板与演进**：在早期的严格同步分离模式下，OpenRLHF 的 vLLM 池生成完一整批回复后，必须停机等待 Actor 池完成 Logprob 计算与反向更新，期间 48 张生成卡全部闲置；反之在生成期间，16 张训练卡也在空转。这直接导致同步分离在 64 卡长推理场景下的集群利用率跌至 43.7%。为了弥补这一结构短板，OpenRLHF 后续版本也陆续引入了 `--colocate_all_models`（共置 + Sleep Mode）以及异步流水线调度选项。

### 3.3 slime 与 AReaL：原生异步缓冲与连续流式 Rollout

面向 16k 到 64k 超长思维链以及多轮工具调用 Agentic RL，以 **slime**（紧耦合 SGLang 与 Megatron）和 **AReaL** 为代表的新一代异步框架直接把「彻底消灭尾气泡」设为第一设计目标：

- **双池异步解耦**：把集群按算力占比划分为 Rollout 推理池（通常占 65% 到 80% 卡数）与 Megatron 训练池（占 20% 到 35% 卡数），中间架设一个支持版本标记与动态采样的轨迹缓冲池（Rollout Buffer）。
- **连续流式采样与部分轨迹续跑**：SGLang 推理池始终处于满负载 Continuous Batching 状态，不再等待整批最慢的那条长回复——一旦某条序列结束并通过异步 Verifier 判定，立即入队并塞入下一道新题；对于极长尾未完成的请求，甚至支持在权重更新到达时执行「暂停、无损热更新权重、保留前缀 KV 或重算后继续生成（Partial Rollout）」，将长度偏斜引发的波次气泡几乎抹平。
- **有界离策略控制**：训练池从缓冲池凑齐目标有效 Batch 立即开跑，训练完毕通过独立 NCCL 通信组或分布式对象存储快速广播新参数版本；同时严格执行 `max_staleness = 1` 策略，并配合截断重要性采样（Truncated Importance Sampling）与 Clip-Higher 抵消轻微离策略偏移，实现接近 90.7% 的集群硬件利用率。

![异步缓冲让 48 张生成卡与 16 张训练卡重叠，消除跨池空等](assets/08-hybrid-engine-arch/fig-04.svg)

### 3.4 控制面编排范式与异步轨迹缓冲器接口

为了直观对比单控制器 SPMD 调度与异步生产者消费者队列的工程形态，以下给出两类代表架构的核心控制骨架。在 verl 的单控制器范式中，Driver 只做逻辑切分与轻量元数据分发，张量始终留在各自 GPU 进程内部：

```python
# verl HybridFlow 风格：单控制器仅分发 DataProto 切片句柄，数据流留在 SPMD Worker 组内
for step in range(total_steps):
    batch = dataloader.next_batch()                              # 仅含轻量 prompt 文本与索引
    gen_batch = actor_rollout_wg.generate_sequences(batch)       # 64 卡全速 vLLM/SGLang Rollout
    rewards = reward_manager.compute_async(gen_batch)            # CPU 沙箱池并行判定
    old_logp = actor_rollout_wg.compute_log_prob(gen_batch)      # 训练态前向重算基准对数概率
    ref_logp = ref_policy_wg.compute_ref_log_prob(gen_batch)     # 可选：RLVR 下可关闭省显存
    adv_batch = compute_grpo_advantage(gen_batch, rewards)       # 组内中心化与优势计算
    metrics = actor_rollout_wg.update_actor(adv_batch)           # 64 卡 FSDP/Megatron 反向更新
```

而在 slime 与 AReaL 的异步分离架构中，Rollout 与 Train 作为两个独立的常驻服务进程各自循环，通过带版本号与背压机制的 `RolloutBuffer` 连接：

```python
# slime / AReaL 风格：生成池与训练池完全解耦，通过有界滞后缓冲池衔接
def rollout_loop(sglang_pool, buffer, max_staleness=1):
    while True:
        # 1. 背压控制：若缓冲池内待消费批次已超限，暂停发题防滞后膨胀
        buffer.wait_if_full(max_pending_steps=max_staleness)
        prompt = prompt_queue.pop()
        traj = sglang_pool.generate_one(prompt, weight_version=current_ver)
        traj.reward = verifier_pool.score(prompt, traj.text)
        buffer.push(traj)

def trainer_loop(megatron_pool, buffer, sglang_pool):
    for step in range(total_steps):
        # 2. 仅拉取版本差满足 (step - traj.weight_version <= max_staleness) 的有效轨迹
        batch = buffer.pop_valid_batch(min_ver=step - 1, target_eff=512)
        megatron_pool.train_step(batch)
        # 3. 通过独立 NCCL 通信组把最新权重版本 step+1 广播给生成池
        sglang_pool.update_weights_from_trainer(new_version=step + 1)
```

这两段代码清晰折射出系统设计的本质取舍：verl 的同步单控制器把算法调试心智负担降到最低，任何人在 10 分钟内就能看懂全流程并插入新的奖励或优势函数；slime 的异步双循环引入了版本戳、背压、部分轨迹中断续跑与跨池通信组管理，工程复杂度明显更高，但在 64 卡以上长思维链场景下能稳定收割 15% 到 30% 的硬件利用率红利。

### 3.5 跨引擎数值一致性与重要性采样漂移

将 vLLM 或 SGLang 推理引擎与 FSDP 或 Megatron 训练引擎拼进同一个 RL 环路后，还有一个经常在千步长训中悄然爆发的隐蔽陷阱——**训推引擎数值不一致（Train-Inference Mismatch）**。

按定义，PPO 与 GRPO 的重要性采样比率为 $`r_t = \pi_{\theta_{\text{train}}}(y_t \mid s_t) / \pi_{\theta_{\text{old}}}(y_t \mid s_t)`$。在理想世界里，第一步刚生成完轨迹还没更新任何参数时，$`r_t`$ 应该严格等于 1.0。但在真实 GPU 上，推理引擎常开启 FP8 权重或 FP8 KV Cache、PagedAttention 分页核、FlashInfer 解码核以及不同的矩阵乘法分块顺序；而训练引擎跑的是 BF16 权重配合 FlashAttention 可变长前向核。哪怕两套引擎加载了比特级完全相同的权重，经过 60 到 80 层 Transformer 的浮点舍入误差累积后，同一个词元在推理端吐出的对数概率与训练端重算的对数概率仍可能出现 0.01 到 0.15 的系统性偏差，在长思维链末端以及 MoE 专家路由边界处甚至会出现专家切换，导致个别词元的未更新比率 $`r_t`$ 直接飙到 3.0 以上！

面对训推数值漂移，生产系统有两套标准解法：第一，在同步架构（verl 默认做法）中，训练阶段直接抛弃推理引擎返回的 `rollout_log_prob`，转而由训练引擎在 `update_actor` 之前用同一套 BF16 前向核统一重算一遍 `old_log_prob`（对应第 4 章时间账里的 `Logprob` 阶段），确保分子与分母同源无偏；第二，在异步架构或追求极致省算力的 FP8 Rollout 场景下，保留推理端采集的 `rollout_log_prob` 作为真实采样分布，同时在损失函数里乘上**截断重要性采样修正系数** $`\min\big(C_{\text{IS}},\, \pi_{\text{train\_old}} / \pi_{\text{rollout}}\big)`$（典型值 $`C_{\text{IS}} = 2.0`$），既忠实反映真实行为策略，又把极端数值毛刺安全截断。

## 第 4 章 CPU 模拟器实算：四组量化账本

运行配套模拟器完整复现本章四组系统架构账本：

```bash
python3 ../08-hybrid-engine-arch/sim_arch.py --scenario all
```

### 4.1 场景一：64 卡 H100 单步四阶段时间账

```text
=== 场景 1：64x H100 单步 RL 训练四阶段时间账（B=512, G=8, L_prompt=1024） ===
模型                L_resp  Rollout  Logprob  Verify   Train   Sync    总计(s)  Rollout%
--------------------------------------------------------------------------------------
Qwen3-8B            2048    53.6s    13.6s    1.8s   32.6s   1.1s   102.7s     52.2%
Qwen3-8B            8192   388.3s    40.7s    1.8s   97.7s   1.1s   529.7s     73.3%
Qwen3-8B           16384  1240.7s    76.9s    1.8s  184.5s   1.1s  1505.1s     82.4%
Qwen3.8-27B         4096   316.7s    74.5s    1.8s  178.9s   2.4s   574.4s     55.1%
Qwen3.5-35B-A3B     8192   197.1s    14.9s    1.8s   35.8s   2.9s   252.6s     78.1%
Llama-3-70B         4096   617.1s   194.9s    1.8s  467.8s   5.3s  1287.0s     48.0%
```

对比前三条 Qwen3-8B 数据可以看到极为陡峭的缩放曲线：回复长度从 2k 放大 8 倍到 16k，Train 耗时按预期增长了 5.7 倍（32.6 秒到 184.5 秒，因为总长度从 3k 增至 17k），而 Rollout 耗时却飙升了 **23.1 倍**（53.6 秒到 1,240.7 秒），原因是 Decode 步数增长 8 倍的同时，KV Cache 读取量也放大近 5 倍，彻底拖慢了每步 HBM 访存。再对比 Qwen3.5-35B-A3B 与 Llama-3-70B：MoE 架构凭借 3B 极小激活参数与 GQA 稀疏 KV（仅 2 个 KV 头），把 8k 长度的 Train 压到 35.8 秒、Rollout 压到 197.1 秒，但正因训练极快，Rollout 耗时占比飙至 78.1%，意味着 MoE 模型做 RL 时更加迫切需要向推理侧倾斜卡池配比。

### 4.2 场景二：verl、OpenRLHF 与 slime 执行拓扑对照

```text
=== 场景 2：verl vs OpenRLHF vs slime 执行拓扑对照（Qwen3-8B 长推理, 64x H100, L=16384） ===
框架与模式                      卡池部署                       步耗时(s)  tok/s/GPU     GPU利用率     重切/同步     最大滞后
----------------------------------------------------------------------------------------------------
verl (HybridEngine 共置)     64卡全共置 (3D重切分)             1507.1        696      78.3%      3.2s        0
OpenRLHF (Ray 同步分离)        48 Rollout + 16 Train      2704.1        388      43.7%      2.4s        0
slime (异步缓冲分离)             48 Rollout + 16 Train      1300.8        806      90.7%      1.9s        1
```

这组对照戳破了一个常见工程误解：**「分离部署并不自动比共置快」**。只要分离池之间还守着同步屏障（OpenRLHF 同步分离），拆成 48 生成 + 16 训练反而会把吞吐从共置的 696 tok/s/GPU 砸到 388 tok/s/GPU（慢了近一半），因为你把总算力切碎后却仍让两池串行排队。分离架构真正释放威力的唯一前提是**开启异步流水重叠（slime 模式）**：当 48 张生成卡与 16 张训练卡并行跑起来并消除波次尾等待后，吞吐反超共置 15.8%（达到 806 tok/s/GPU），利用率从 78.3% 跃升至 90.7%，而付出的代价仅仅是可控的 1 步策略滞后。

### 4.3 场景三：同步屏障与有界异步的吞吐及 ESS 权衡

```text
=== 场景 3：同步屏障 vs 有界异步流水线（吞吐、气泡与有效样本比 ESS） ===
流水策略                                  步耗时(s)  tok/s/GPU     气泡%     均滞后  Var(rho)    ESS比例
------------------------------------------------------------------------------------------
严格同步 (k=0, 屏障等待)                        80.2       3269   42.6%    0.00     0.000   100.0%
单步异步 (k=1, One-Step Off-Policy)         42.9       6118   25.3%    0.68     0.217    82.2%
有界异步 (k=2, 缓冲队列)                        40.8       6419   21.6%    1.30     0.455    68.7%
深度异步 (k=4, 高漂移风险)                       38.7       6778   17.3%    2.61     1.123    47.1%
```

![单步异步把气泡砍去四成且 ESS 保在 82%，滞后 4 步则腰斩](assets/08-hybrid-engine-arch/fig-05.svg)

观察表中的边际收益拐点：从 $`k = 0`$ 迈向 $`k = 1`$，系统几乎吃下了异步化 85% 的硬件红利（步耗时从 80.2 秒砍半到 42.9 秒，吞吐暴涨 87%），同时平均滞后仅 0.68 步、ESS 仍高达 82.2%。如果把有效吞吐定义为原始吞吐乘以 ESS 比例，我们可以顺手算一笔极其醒目的账：
- $`k = 0`$：$`3269 \times 1.000 = 3269`$ 等效同策略 tok/s/GPU
- $`k = 1`$：$`6118 \times 0.822 = 5029`$ 等效同策略 tok/s/GPU（**全局最高**）
- $`k = 2`$：$`6419 \times 0.687 = 4410`$ 等效同策略 tok/s/GPU
- $`k = 4`$：$`6778 \times 0.471 = 3192`$ 等效同策略 tok/s/GPU（**反不如严格同步**）

这条计算完美印证了生产实践的共识：**单步有界异步（One-Step Off-Policy，$`k = 1`$）是收益最高的甜蜜点**，盲目放宽滞后上限看似推高了表面 Token 吞吐，实际有效统计学习速率反而倒退。

### 4.4 场景四：控制面扩展账（8 卡到 512 卡）

```text
=== 场景 4：控制面扩展账（Driver 传张量 vs SPMD 纯元数据 RPC，8 到 512 卡） ===
    集群规模    Driver传数(s)     SPMD元数据(s)    Driver内存GiB    SPMD内存GiB      加速比
----------------------------------------------------------------------------
       8           1.05          0.054            5.6         0.26    19.5x
      32           3.96          0.086           22.4         0.30    46.0x
      64           7.84          0.109           44.8         0.35    71.7x
     256          31.13          0.201          179.2         0.63   155.2x
     512          62.19          0.302          358.4         1.02   205.8x
```

![512 卡下 Driver 传张量耗时 62 秒，SPMD 元数据仅 0.3 秒](assets/08-hybrid-engine-arch/fig-06.svg)

在 8 卡小实验机上，Driver 传张量仅耗时 1.05 秒、吃 5.6 GiB 内存，开发阶段完全察觉不到异样；可一旦把这套未经解耦的脚本直接拉到 256 卡或 512 卡集群上线，Driver 节点的 Ray Plasma Store 占用会瞬间冲上 179.2 GiB 乃至 358.4 GiB，触发惨烈的集群级 OOM 崩溃与每步超过一分钟的序列化卡顿。这也是所有大集群 RL 框架在压测阶段都必须强制检查「Driver 进程 RSS 内存与单步 RPC 延迟是否对 $`N`$ 近似无关」的原因。

## 第 5 章 生产排障与系统架构诊断手册

| 异常现象 | 核心观测信号 | 根因定位 | 工程处置与调参 |
|---|---|---|---|
| 64 卡以上集群扩卡不提速，Driver 节点 CPU 与内存持续告急 | Ray Dashboard 显示大量对象溢写（Object Spilling）到磁盘，主节点内存超 100 GiB | 控制面代码误将 `log_probs`、`logits` 或大批量文本张量 `ray.get()` 回 Driver 汇总 | 改为 SPMD `RayWorkerGroup` 分片直传，Driver 仅保留标量指标与分片索引；开启分布式 ObjectRef 点对点拉取 |
| 异步分离集群表面吞吐极高，但测试集准确率反复震荡不收敛 | 监控显示 `mean_policy_lag > 2.5`，`clip_frac` 超 35%，ESS 跌破 55% | 生成池远快于训练池，缓冲队列积压大量过期版本轨迹 | 强制开启 `max_staleness = 1` 硬门限与队列背压（Buffer 满时暂停发题）；调小生成池卡数或扩大训练池比例 |
| 同卡共置重切分阶段偶发 NCCL 超时死锁 | 日志卡在 `AllGather` 或 `update_weights`，部分 GPU 显存残留 | 推理引擎与训练引擎共享默认进程组或睡眠前未清空异步 CUDA 流 | 为权重同步建立独立 NCCL 通信组；阶段切换前强制执行 `torch.cuda.synchronize()` 与空缓存清理 |
| 推理池 GPU 利用率呈锯齿状，每波次后半段跌到 15% 以下 | 单批 4,096 条里前 90% 耗时 30 秒完成，最后 50 条耗时 180 秒 | 同步屏障叠重尾长度分布，未开连续流式调度或超长截断 | 在异步框架中开启 Continuous Rollout + Partial Rollout 续跑；在共置框架中缩短单步最大长度分阶段课程或按长短题分桶 |
| 推理引擎生成的 `old_log_prob` 与训练引擎重算结果存在系统偏移 | 两者绝对差均值大于 0.02，第一步 Epoch 0 的比率 $`r_t`$ 就偏离 1.0 | 推理端使用 FP8 KV 或不同 FlashAttention 核，与训练端 BF16 存在数值差异 | 在训练前先由训练引擎统一重算一次 `old_log_prob`（确保同源基准），或在重要性比率上启用截断校正 |

### 5.2 三档集群规模的参考架构蓝图（8 卡、64 卡与 512 卡）

不同卡数与网络条件下的最优架构大相径庭，照搬千卡论文配置跑 8 卡实验机只会徒增运维负担，而拿单机脚本硬撑百卡集群则会撞上控制面墙。以下给出三档常见算力规模的参考部署形态：

1. **8 卡单机实验集群（如单台 8x H100 或 8x H200）**：机内 NVSwitch 全互联提供高达 450 GB/s 的单向带宽，没有任何跨机 InfiniBand 通信瓶颈。首选 **verl 全共置单控制器（FSDP + vLLM 或 SGLang + Sleep L2）**。对于 Qwen3-8B，推理开 8 副本 TP1、训练开 8 卡 ZeRO-3；对于 Qwen3.8-27B，推理开 4 副本 TP2、训练开 8 卡 ZeRO-3 配合参数与优化器卸载。全流程 0 滞后同策略、单步重切分耗时不到 1.5 秒，最适合算法快速消融与新奖励函数验证。
2. **64 卡主力生产集群（8 台 8 卡机，400G InfiniBand 互联）**：跨机通信与重尾波次等待开始成为主矛盾。若任务以 2k 到 4k 对话对齐或短推理为主且要求严格同策略，继续沿用 **verl HybridEngine 共置**，把 FSDP 跨机切分改为 Hybrid Sharding（机内 ZeRO-3 + 机间数据并行复制，大幅削减跨机 `AllGather` 流量）；若任务转向 8k 到 16k 长思维链或代码 Agentic RL，直接切换至 **slime 有界异步分离（48 卡生成池 + 16 卡训练池，`max_staleness = 1`）**，生成池跑 48 副本或 24 副本连续流式 Rollout，训练池跑 Megatron TP2/TP4 + DP，配套独立的 4 到 8 台 64 核 CPU 沙箱节点集群，实测可把集群有效利用率推上 90%。
3. **256 到 512 卡大型推理集群（32 到 64 台机，多轨 InfiniBand 网络）**：到了这个规模，单点控制面、节点硬件静默故障与权重广播风暴成为首要敌人。系统必须同时落实四道硬改造：第一，Ray Head 控制节点单独隔离在无 GPU 高内存宿主机上，严格遵守纯元数据 SPMD 分发（确保单步调度稳定在 0.3 秒以内）；第二，全面采用**异步分离 + 独立分层权重同步网络**（先从训练池 Rank 0 到生成池各节点组长走跨机 IB 广播，再在机内走 NVLink 分发至各推理副本，详见 [RL-10](./10-weight-sync.md)）；第三，轨迹缓冲池独立持久化或高可用部署，当某台推理节点发生 Xid 硬件报错掉卡时，训练池不中断，仅将受损副本摘出并把未完成提示词自动重排至健康副本；第四，按长推理占比动态配置 70% 到 80% 的 Rollout 卡池与独立 CPU 验证集群，并上线全链路 ESS 与滞后监控告警。

在检查点容错方面，大集群切忌让全集群 GPU 同步停机等待慢速对象存储落盘。生产级做法是采用**异步分层检查点（Asynchronous Two-Tier Checkpointing）**：训练步完成后先由各张 GPU 在 1 到 2 秒内通过 PCIe Gen5 把模型与优化器分片拷贝至本地主机锁页内存或本地 NVMe 盘，随即释放 GPU 立刻投入下一轮训练步，再由后台 CPU 守护线程慢慢将数据流式上传至远端分布式对象存储。这套机制能够将 70B 模型每 50 步一次的持久化停机开销从 45 秒压缩到不足 2 秒，同时确保在多节点发生意外抢占或硬件掉卡时，能够在两分钟内完成断点恢复与健康副本接管，避免数小时的算力白白付诸东流。

## 第 6 章 上线核对清单、代码练习与自测题

### 6.1 上线核对清单

- [ ] **四阶段火焰图建账**：集群启动后前 5 步已记录 `T_rollout`、`T_logprob`、`T_verify`、`T_train` 与 `T_sync` 五项耗时占比，明确主瓶颈位于推理侧还是训练侧。
- [ ] **禁止同步分离空转**：若采用 Rollout 与 Train 独立卡池，必须启用异步缓冲流水线并配置 `max_staleness = 1`；若算法强约束严格 0 滞后同策略，则采用 verl 式全共置架构而非同步分离。
- [ ] **控制面零大张量红线**：已审计 Driver 进程代码，确保无全集群张量 `ray.get()` 汇聚操作，256 卡以上主节点常驻内存稳定低于 4 GiB、单步调度耗时低于 0.5 秒。
- [ ] **有效样本比监控**：异步流水线上线 `mean_policy_lag`、`rho_var` 与 `ESS%` 实时指标，设定 `ESS% < 70%` 自动降速或告警阈值。
- [ ] **独立权重同步组**：权重广播与 3D 重切分走独立通信组并完成冷热同步压测，确保同步耗时控制在总步时的 3% 以内。

### 6.2 配套代码练习

1. 修改 [`../08-hybrid-engine-arch/sim_arch.py`](../08-hybrid-engine-arch/sim_arch.py) 中 `estimate_step_profile` 的 `gpu_key` 为 `h200-141g`（HBM 带宽从 3.35 TB/s 升至 4.80 TB/s，BF16 算力同为 989 TFLOPS），量化对比 Qwen3-8B 在 16k 长度下 Rollout 耗时缩短了多少百分比，以及 Rollout 占比发生的变化。
2. 在 `simulate_async_staleness` 中把单步 KL 步长 `per_step_kl` 从 0.018 放大到 0.040（对应激进大学习率场景），观察 $`k = 1`$ 与 $`k = 2`$ 的 ESS 分别跌到多少，说明为何激进学习率下更需收紧异步滞后。
3. 在 `simulate_topologies` 中为 64 卡 Qwen3-8B 16k 场景尝试不同的分离配比（例如 52:12 与 40:24），验证哪种配比下 slime 异步吞吐达到峰值。

### 6.3 自测题

1. 为什么在 64 张 H100 上，同样是回复长度扩大 8 倍（2k 到 16k），Actor 训练耗时只涨了 5.7 倍，而 Rollout 耗时却暴涨了 23.1 倍？
2. 为什么在 64 卡长推理基准上，OpenRLHF 同步分离（48 Rollout + 16 Train）反而比 verl 全共置慢了近一倍，但换成相同 48:16 配比的 slime 异步缓冲后就反超共置 15.8%？
3. 用有效吞吐等于原始吞吐乘以 ESS 比例的口径解释：为什么生产级异步 RL 系统通常把最大策略滞后严格封顶在 $`k = 1`$ 或 $`2`$，而不追求 $`k = 4`$ 带来的更高表面 Token 速率？

---

[目录](./README.md) ｜ [上一章](./07-grpo-dapo.md) ｜ [下一章](./09-colocate-disagg.md) ｜ [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/08-hybrid-engine-arch.ipynb)
