# RL-13｜系统｜FSDP2 与 Megatron 混合并行：Actor 训练切分与 Rollout 推理切分的重映射代价

> **一句话主张**：当强化学习模型迈入 70B 稠密与 671B 稀疏 MoE 规模并叠加 16k 以上长上下文，单靠纯数据并行或基础分片会瞬间撞穿显存墙，Actor 训练侧必须动用 FSDP2（DTensor 加 TP 与 CP）或 Megatron 5D 混合并行；然而推理引擎天然偏好无流水线、无上下文切分的机内大 TP 或大 EP 切分，两端切分错配会在每步同步时引发高昂的跨机重映射代价——选型的核心在于先跨过显存墙，再对齐机内 TP 与 MoE EP 切分，把跨引擎重排压到单步时间的 1% 以内。

**阅读地图**：第 1 章从 5D 并行维度与物理互联拓扑映射出发，拆解训练与推理两侧并行切分天然错配的根源；第 2 章建立单卡静态与长上下文激活显存墙模型、PP 气泡公式，以及跨拓扑重映射的物理流量方程；第 3 章剖析 PyTorch FSDP2（DTensor）与 Megatron-Core 在 verl、OpenRLHF 中的工程实现差异及 QKV、SwiGLU、MoE 专家权重桥接机理；第 4 章用 CPU 模拟器实算显存墙越界点、64 卡 70B 引擎对照、六组重映射矩阵与 256 卡 H200 上 671B MoE 的 5D 账本；第 5 章给出四象限选型手册、关键调参规则与典型切分错位排障；第 6 章提供核对清单与自测题。

**配套代码与练习**：本章模拟器与单元测试位于 [../13-hybrid-parallel/](../13-hybrid-parallel/)，包含 `sim_parallel.py` 与 `test_parallel.py`（12 组单元测试，纯 Python 3.10+ 标准库），可直接在本机或 [Colab Notebook](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/13-hybrid-parallel.ipynb) 中一键复现。

## 导读：五条量化结论

- **16k 长上下文下激活显存成为最先撞穿 H100 80 GiB 的显存墙**：Qwen3.8-27B 在 8 卡 H100 上启用 FSDP2 与选择性重算（CP 为 1）时，静态状态占 52.8 GiB、动态激活高达 70.2 GiB，合计 122.9 GiB 直接溢出；切至 CP 为 2 配全激活重算后，动态激活骤降至 13.3 GiB，总显存 66.1 GiB 安全落位。Llama-3-70B 在 64 卡 H100 上不切 TP 与 CP 时激活高达 117.8 GiB（总计 136.8 GiB 溢出），开启 TP 为 4、CP 为 2 后总显存压至 22.7 GiB（第 2 章、第 4 章）。
- **64 卡 70B 规模下 FSDP2 与 Megatron 单步总耗时相差不足 1%**：在 64 卡 H100 跑 Llama-3-70B（16k 上下文，映射到 vLLM TP 为 8），FSDP2（TP 为 8、CP 为 1）单卡显存仅 22.7 GiB、训练步时 82.80 s、重映射 0.43 s，合计 83.22 s；Megatron（TP 为 8、PP 为 2）单卡显存 35.0 GiB、PP 气泡 1.5%、训练步时 82.72 s、重映射 0.27 s，合计 82.99 s（第 3 章、第 4 章）。
- **对齐 TP 且消除 PP 塌缩能将重映射延迟压低 16 倍**：Llama-3-70B 映射到 vLLM TP 为 8 时，若训练采用 Megatron（TP 为 8、PP 为 1），机内 NVLink 与跨机 IB 搬运量均为 0.0 GiB，仅需 14.0 ms 本地 HBM 张量重排加屏障，端到端仅耗 0.059 s；一旦错配为 FSDP2（TP 为 4、DP 为 16），同步须同时搬运 115.1 GiB 机内 NVLink 流量与 30.8 GiB 跨机 IB 流量，重映射耗时飙升至 0.952 s（第 2 章、第 4 章）。
- **超大规模 MoE 的专家并行错配比流水线塌缩更具破坏性**：在 256 卡 H200（141 GiB）上运行 DeepSeek-V3-671B（FP8 推理权重），Megatron（TP 为 4、PP 为 4、EP 为 8）单卡显存 122.0 GiB、训练步时 25.52 s；当推理侧对齐为 vLLM（TP 为 8、EP 为 8）时，重映射仅需 1.761 s；若推理侧改为 TP 为 1、EP 为 32 的超大专家并行，单轨 IB 叠加跨机专家重分布将重映射耗时推高至 13.394 s（放大 7.6 倍），吃掉训练步时的一半以上（第 4 章、第 5 章）。
- **切分引擎选型遵循清晰的两条物理分水岭**：32B 以下稠密模型与小集群（8 至 32 卡）首选 FSDP2 加 CP，零流水线气泡且无缝复用 HuggingFace 生态；671B 级稀疏 MoE 或 256 卡以上超大规模集群必须转向 Megatron 5D 混合并行，同时优先对齐推理端的 TP 与 EP 拓扑（第 3 章、第 5 章）。

![5D 混合并行把高频通信锁进 NVLink，将低频切分放上跨机 IB](assets/13-hybrid-parallel/fig-01.svg)

## 第 1 章 5D 混合并行与训练推理切分的天然错配

当模型规模停留在 7B 至 14B、上下文停留在 4k 时，简单的单维数据并行（FSDP2 ZeRO-3）就能轻松搞定 Actor 训练，甚至单卡就能放下完整的推理引擎。然而进入 70B 稠密模型、671B 稀疏 MoE 与 16k 至 32k 长思维链强化学习后，单张 GPU 的 80 GiB 或 141 GiB HBM 迅速捉襟见肘，系统被迫展开完整的 **5D 混合并行**，将不同通信频率的维度严密绑定到三级物理互联硬件上（如图 1 所示）：

1. **张量并行（TP）与序列并行（SP）——锁在机内 NVLink 域（450 GB/s）**：切分每一层注意力的投影矩阵与前馈网络的列行权重，每层前向反向各产生 2 次 AllReduce（SP 下拆为 AllGather 与 ReduceScatter）。由于通信发生于每一层内部、极难完全隐藏，TP 几乎必须严格限制在单机 8 卡 NVLink 域内（$`T \le 8`$）。
2. **上下文并行（CP）与专家并行（EP）——置于机内或邻近节点 IB 域**：CP 将超长序列沿序列维度切分给多张卡，借助 Ring Attention 或 Ulysses All-to-All 把注意力与激活显存按 $`1 / \text{CP}`$ 线性削减；EP 将 MoE 层的 64 至 256 个路由专家分散到多张卡上，每层通过 All-to-All 完成词元路由分发与归并。
3. **流水线并行（PP）与数据并行（DP）——放在最外层跨机 IB 域**：PP 按网络层数切分模型，相邻阶段间只需点对点传输一次激活张量，通信带宽需求最小，代价是引入流水线启动排空气泡；DP 在步末做一次梯度规约，最容易与反向传播重叠。

### 训练与推理的切分目标背道而驰

矛盾在于，**Actor 训练侧和 Rollout 推理侧面对的是截然不同的硬件约束**，导致两端各自的最优并行拓扑天然错配：

- **Actor 训练侧**：必须同时装下权重、梯度、FP32 AdamW 一二阶动量（共计 16 字节/参数，是纯 BF16 推理权重的 8 倍）以及随序列长度线性增长的反向传播激活值。因此训练侧倾向于用高 DP（ZeRO-3 全切）、中等 TP、CP 切长序列，以及在百亿 MoE 和百卡以上启用 PP 压缩静态显存。
- **Rollout 推理侧**：没有优化器也没有反向激活，唯一追求的是**极低单步解码延迟**与**大块连续 KV 缓存**。推理侧极度排斥 PP（流水线气泡在变长连续批处理下调度复杂且拉长首词元延迟，因此绝大多数线上推理部署坚持 `PP_infer = 1`），通常也关闭 CP（`CP_infer = 1`），转而偏好机内大 TP（如 70B 用 `TP = 8`）吃满 8 卡 HBM 聚合带宽，或在 671B MoE 上启用高 EP 加 DP 摊薄专家显存。

正是这套“训练要多维切分省显存、推理要扁平大 TP 抢延迟”的结构性冲突，造就了大规模 RL 系统里绕不开的**跨拓扑权重重映射**（Cross-Layout Resharding）问题。

## 第 2 章 显存墙、流水线气泡与重映射物理流量模型

为了在动工写配置前就算清一套 5D 方案会不会 OOM、跑得快不快、重映射贵不贵，必须先建立三组精确的物理账本方程。

### 账本一：Actor 单卡显存墙方程

在总卡数为 $`W = \text{TP} \cdot \text{PP} \cdot \text{CP} \cdot \text{DP}`$ 的训练池中，单卡显存占用由**静态参数状态**与**动态反向激活**两部分构成。

对稠密模型（总参数 $`N`$），每张卡分摊到的局部参数量为 $`N / (\text{TP} \cdot \text{PP})`$，在数据与上下文并行域（规模 $`D_{\text{sh}} = \text{DP} \cdot \text{CP}`$）上按 ZeRO 分片等级 $`z \in \{0, 1, 2, 3\}`$ 切分，单参数静态字节 $`b_{\text{adam}}(z, D_{\text{sh}})`$ 在 ZeRO-1（Megatron 分布式优化器）下为 $`4 + 12 / D_{\text{sh}}`$，在 ZeRO-3（FSDP2 全分片）下为 $`16 / D_{\text{sh}}`$。对 MoE 模型（约 92% 参数位于路由专家，8% 位于共享层与注意力），专家参数额外沿 EP 切分：

$$M_{\text{static}} = \frac{N_{\text{shared}}}{\text{TP} \cdot \text{PP}} \cdot b_{\text{adam}}(z, \text{DP}\cdot\text{CP}) + \frac{N_{\text{expert}}}{\text{EP} \cdot \text{PP}} \cdot b_{\text{adam}}(z, D_{\text{exp}}) + M_{\text{ctx}}$$

其中 $`M_{\text{ctx}} \approx 2.5\text{ GiB}`$ 为 CUDA 运行时与 NCCL 通信缓冲开销。

动态激活显存是长上下文 RL 最容易引爆 OOM 的雷区。令单卡微批为 $`b_m`$、全局序列长度为 $`S`$、隐藏维度为 $`h`$、词表大小为 $`V`$，经上下文并行切分后单卡序列长度为 $`S_{\text{loc}} = S / \text{CP}`$，本地层数为 $`L_{\text{loc}} = L / \text{PP}`$。采用 1F1B 流水线调度时，第一阶段最多需同时在显存中暂存 $`\max(1, \text{PP})`$ 个在途微批的激活：

$$M_{\text{act}} = \max(1, \text{PP}) \cdot L_{\text{loc}} \cdot \frac{c_{\text{ckpt}} \cdot b_m S_{\text{loc}} h}{\text{TP}} + \frac{4 b_m S_{\text{loc}} V}{\text{TP}} + M_{\text{work}}$$

其中重算系数 $`c_{\text{ckpt}}`$ 在无重算时为 34 字节/词元/维，选择性重算（仅重算注意力）约为 11，全层重算（仅保留每层输入）压低至 2（外加单层重算工作区 $`M_{\text{work}} = 18 b_m S_{\text{loc}} h / \text{TP}`$）。安全运行门槛要求 $`M_{\text{static}} + M_{\text{act}} \le 0.92 \cdot M_{\text{HBM}}`$，预留 8% 给显存分配器碎片与同步暂存桶。

### 逐项手算：Llama-3-70B 在 16k 上下文下的显存爆点

为了看清激活显存为何比静态权重更早击穿 80 GiB H100，把 Llama-3-70B（70.6B 参数、80 层、隐藏维 $`h = 8192`$、词表 $`V = 128,256`$）在 64 卡 H100 上跑 $`S = 16,384`$、微批 $`b_m = 1`$ 的各项数字逐一展开：

- **纯数据并行 FSDP2（TP 为 1、CP 为 1、DP 为 64、选择性重算）**：静态显存经 64 路 ZeRO-3 均摊后，每张卡仅占 $`70.6 \times 10^9 \times (16 / 64) / 2^{30} + 2.5 \approx 18.9\text{ GiB}`$，看上去宽裕极了。可一进入前向传播，80 层选择性激活需占 $`80 \times 11 \times 16384 \times 8192 / 2^{30} \approx 110.0\text{ GiB}`$，再叠加末尾词表交叉熵的 FP32 Logits 张量 $`16384 \times 128256 \times 4 / 2^{30} \approx 7.8\text{ GiB}`$，光动态激活就飙至 **117.8 GiB**，合计 136.8 GiB 当场击穿 80 GiB 物理显存！
- **加入 TP 为 4、CP 为 2 与全层重算（DP 为 8）**：静态部分仍跨 $`\text{TP} \times \text{CP} \times \text{DP} = 64`$ 张卡全分片，稳稳停在 18.9 GiB；而局部序列长度腰斩为 $`S_{\text{loc}} = 8192`$、隐藏维度再被 TP 切为四分之一、每层只需保留输入边界（$`c_{\text{ckpt}} = 2`$），80 层保存激活骤降至 $`80 \times 2 \times 8192 \times 8192 / (4 \times 2^{30}) \approx 2.5\text{ GiB}`$，加上单层重算工作区与词表 Logits（同被 TP 切为四分之一，约 1.3 GiB），动态激活总量压缩 31 倍至仅 **3.8 GiB**，单卡总显存落在极其从容的 22.7 GiB！

这笔手算揭示了长思维链 RL 显存治理的第一铁律：**64 卡以上规模下，静态权重与优化器早已被分布式分片压到 20 GiB 级别，真正把显存撑爆的是随 $`S \cdot L \cdot h`$ 线性膨胀的激活与随 $`S \cdot V`$ 膨胀的词表 Logits**，治本之策只能是 TP、CP 与全激活重算的联合切分。

![16k 长上下文下不切上下文并行即触发显存溢出（136.8 GiB）](assets/13-hybrid-parallel/fig-02.svg)

### 账本二：流水线气泡与有效 MFU

引入 PP 后，每步全局批次数 $`B_g`$ 拆分为 $`M = B_g / (\text{DP} \cdot b_m)`$ 个微批。标准 1F1B 调度的理论流水线气泡率为：

$$\text{Bubble}_{\text{PP}} = \frac{\text{PP} - 1}{\text{PP} - 1 + M}$$

为了进一步压缩深流水线的空转气泡，Megatron-Core 引入了**交错虚拟流水线**（Interleaved 1F1B / Virtual Pipeline Parallelism，记虚拟阶段数为 $`V`$）：将原本连续分配给某一张卡的 $`L / \text{PP}`$ 层拆分成 $`V`$ 个不连续的层块交错排布，使流水线启停空转时间缩小为原来的 $`1 / V`$（即 $`(\text{PP} - 1) / V`$ 对比有效计算 $`M`$），理论气泡率随之降至：

$$\text{Bubble}_{\text{VPP}} = \frac{\text{PP} - 1}{\text{PP} - 1 + V \cdot M}$$

但虚拟流水线是一把典型的双刃剑：一方面，层间点对点激活通信频次也随之放大 $`V`$ 倍，在跨机 IB 带宽吃紧时容易把暴露通信拉高；另一方面，它让权重重映射的路由表变得更碎片化——推理侧按连续层号 0 至 79 加载权重时，桥接器不再是从单个 PP 阶段连续拉取一块整段层，而是需要跨所有 PP 阶段反复来回跳跃收集交错层，增加了元数据对齐与分桶打包的复杂度。因此，在 64 卡 70B 级别（PP 等于 2，气泡仅 1.5%）通常完全不必开启 VPP；只有到了 256 卡以上、PP 等于 4 至 8 且微批数受限的超大模型场景，才值得启用 $`V = 2`$ 的交错流水线来压平气泡。

叠加暴露在外的 TP、CP、FSDP2 全分片以及 MoE EP 通信折损 $`\phi_{\text{comm}}`$，集群有效算力利用率为 $`\text{MFU}_{\text{eff}} = \text{MFU}_{\text{base}} \cdot (1 - \text{Bubble}_{\text{PP}}) \cdot (1 - \phi_{\text{comm}})`$。当全局批不大而 PP 切得过深（如 PP 等于 4 或 8 且微批不足）时，气泡会迅速吞噬掉 PP 省下的通信优势。

### 账本三：跨拓扑重映射的四类物理搬运流量

从训练布局 $`(\text{TP}_t, \text{PP}_t, \text{CP}_t, \text{EP}_t, \text{DP}_t, z)`$ 重映射到推理布局 $`(\text{TP}_i, \text{PP}_i = 1, \text{EP}_i)`$ 时，单步重映射延迟由四类物理搬运叠加 HBM 张量布局重排构成：

1. **ZeRO-3 / FSDP2 解分片聚合**：单阶段权重 $`S_{\text{w}} / (\text{TP}_t \text{PP}_t)`$ 需在 $`\text{DP}_t`$ 域做 AllGather，若 $`\text{DP}_t \text{TP}_t \le 8`$ 落在 NVLink，否则跨 IB。
2. **TP 错配重切（$`\text{TP}_t \neq \text{TP}_i`$）**：需按 $`\max(\text{TP}_t, \text{TP}_i)`$ 汇聚再重切，搬运字节 $`\frac{S_{\text{w}}}{\text{PP}_t} \cdot \left(1 - \frac{1}{\max(\text{TP}_t, \text{TP}_i)}\right)`$，落在机内 NVLink（前提两者均不超过 8）。
3. **PP 跨机塌缩（$`\text{PP}_t > 1 \to \text{PP}_i = 1`$）**：每个推理副本必须从远端 $`\text{PP}_t - 1`$ 个流水线阶段跨 IB 拉取缺失的 $`(\text{PP}_t - 1) / \text{PP}_t`$ 层权重，经推理节点 $`\min(\text{TP}_i, N_{\text{NIC}})`$ 条轨道并行接收：

$$V_{\text{ib}}^{\text{pp}} = \frac{S_{\text{w}}}{\min(\text{TP}_i, N_{\text{NIC}})} \cdot \frac{\text{PP}_t - 1}{\text{PP}_t}$$

4. **MoE 专家重分布（$`\text{EP}_t \neq \text{EP}_i`$）**：比例为 $`|\text{EP}_t - \text{EP}_i| / \max(\text{EP}_t, \text{EP}_i)`$ 的专家权重需改变归属卡，当任一端 EP 超过单机 8 卡时全部转化为跨机 IB 点对点流量。

此外，只要涉及引擎切换（如 Megatron 到 vLLM/SGLang）或 TP 变化，就必须在 HBM 内执行融合矩阵重排（QKV 交错排布转连续排布、SwiGLU 门控与上投影拆分重拼），耗时为 $`T_{\text{perm}} = 2 (S_{\text{w}} / \text{TP}_i) / B_{\text{hbm}}^{\text{eff}}`$。

## 第 3 章 开源实现机理：FSDP2 DTensor 与 Megatron 权重桥接器

在 verl、OpenRLHF 与 PyTorch 生态的演进中，Actor 训练引擎形成了 **FSDP2（DTensor）** 与 **Megatron-Core** 两大技术阵营，它们与 vLLM/SGLang 推理引擎对接时的工程复杂度存在本质区别。

![Actor 到 Rollout 重映射须跨越分片聚合、层汇聚与融合重排](assets/13-hybrid-parallel/fig-04.svg)

### PyTorch FSDP2（DTensor）：声明式网格与自然 HuggingFace 对齐

传统 FSDP1 采用一维扁平参数视图（`FlatParameter`），虽然省显存，但在与 TP、CP 组合以及向推理引擎逐张量导出权重时极其别扭——切分元数据藏在扁平数组里，想单独取出一层权重重排几乎必须先把整块扁平参数全部解包。

**PyTorch FSDP2** 彻底摒弃了 `FlatParameter`，转而将每个参数原生表示为 `DTensor`（Distributed Tensor），挂载在显式声明的多维 `DeviceMesh`（例如二维 `(dp, tp)` 或三维 `(dp, cp, tp)` 网格）上，沿第 0 维按参数粒度分片：

- **显存与易用性优势**：模型代码直接沿用标准 HuggingFace `transformers` 结构，权重命名与 vLLM/SGLang 几乎一一对应。开启 `fully_shard()` 配合 `parallelize_module()`（TP）和 Ring Attention（CP）后，新发布的开源架构（如 Qwen3、GQA、混合线性注意力）当天就能跑通 RL 后训练，几乎零适配周期。
- **重映射桥接路径**：同步权重时，FSDP2 调用 `dtensor.full_tensor()` 按层或按桶在 DP 网格内触发局部 AllGather，随即在 HBM 内按推理侧 `TP_infer` 维度切片移交给 vLLM/SGLang。由于每张卡都持有全模型的全部层（`PP = 1`），不存在 PP 跨机层汇聚，唯一的开销在于跨机 DP 规模过大时 AllGather 经过 IB。

以 64 卡 H100（8 个节点）跑 Llama-3-70B 为例，FSDP2 的三维网格通常声明为 `mesh_shape = (8, 2, 4)`，对应 `mesh_dim_names = ("dp", "cp", "tp")`：最内层 4 卡 TP 落在半台节点的高速 NVLink 内；中间层 2 卡 CP 与之合占完整的单机 8 卡 NVLink 域，使得长序列的 Ring Attention 通信几乎完全不碰跨机网卡；最外层 8 路 DP 跨 8 个物理节点走多轨 400G IB，且支持进一步拆分为 `(dp_replicate=2, dp_shard=4)` 的 HSDP 结构，把权重同步的 AllGather 半径再压半。

### 分布式检查点与弹性扩缩容兼容性

在长达数天甚至数周的大规模 RL 后训练中，节点故障重启与中途调整集群规模（例如从 64 卡扩容到 128 卡，或将训练配置从 `TP=4, PP=2` 切换为 `TP=8, PP=1`）是家常便饭。两套引擎在检查点格式上的工程体验差异同样值得计入长期维护账本：

- **PyTorch DCP（Distributed Checkpoint，FSDP2 原生配套）**：基于每个参数自带的 `DTensor` 全局张量坐标元数据落盘，允许任意卡数、任意 `(dp, cp, tp)` 拓扑无痛加载同一份检查点，无需事先跑耗时的离线权重合并与重切脚本，非常适合频繁调参和弹性 Spot 节点环境。
- **Megatron Distributed Checkpoint（Torch Dist / Zarr 格式）**：现代 Megatron-Core 已摒弃早期严格绑定 `(TP, PP, EP)` 秩号的一卡一文件旧格式，通过统一分布式检查点支持跨拓扑重加载；但由于融合 QKV 与 MoE 专家权重在层内做了定制打包，导出为标准 HuggingFace safetensors 给外部推理或评测集群使用时，仍必须维护一份经过严格单测的格式转换脚本，一旦模型结构升级（如新增 MLA 潜变量注意力或共享专家），转换器与桥接器必须同步演进。

### 序列打包与变长上下文下的 CP 负载均衡

强化学习批次的序列长度分布极度不均（正如第 11 章所示，同一批次内既包含 500 词元的短答，又包含 16k 词元的超长思维链）。如果开启上下文并行（CP）后直接按传统均匀定长切分，每条长序列在因果掩码（Causal Mask）下呈现上三角计算分布——序列前半段（前 8k 词元）只需跟极短前缀做注意力，计算量只有后半段（后 8k 词元）的三分之一！不经均衡直接把前半段交给 Rank 0、后半段交给 Rank 1，Rank 0 早早算完干等，Ring Attention 效率直接打六折。

工程上的标准解法是**双端折返切片**（Zigzag Ring Attention）配合**变长序列打包**（Unpadded Sequence Packing / Varlen FlashAttention）：把每条长度 $`S`$ 的序列切为 $`2 \cdot \text{CP}`$ 块，由第 $`j`$ 张卡同时拿第 $`j`$ 块与倒数第 $`j`$ 块（例如 CP 为 2 时，Rank 0 拿第 0 块与第 3 块，Rank 1 拿第 1 块与第 2 块），使每张卡承担的因果注意力有效三角面积严格相等；再通过 `cu_seqlens` 累积长度索引把多条短轨迹紧密拼装到同一张固定词元预算的打包微批中，彻底消除填充零词元（Padding Token）带来的算力与激活显存双重浪费。这一组合在 FSDP2 与 Megatron-Core 两条路线上均已原生支持，也是把 16k 长上下文训练 MFU 稳在 45% 以上的必备底盘。

### Megatron-Core：极致通信定制与 QKV/SwiGLU 融合桥接

当模型跨入 70B 以上大集群或 671B 稀疏 MoE 时，Megatron-Core 凭借手工优化的融合算子（Grouped GEMM 专家并行、1F1B 与交错虚拟流水线 VPP、分布式优化器与计算通信精细重叠）展现出更高的硬件上限。但它与 vLLM/SGLang 之间的**权重桥接器**（Weight Bridge）也复杂得多，必须严密处理三类张量布局翻译：

1. **融合 QKV 的交错布局解包**：以 Llama-3-70B 的 GQA（64 个查询头、8 个键值头、每头 128 维、隐藏维 8192）为例，一个完整的 QKV 投影输出维度为 $`(64 + 8 + 8) \times 128 = 10,240`$。在 Megatron 的 `linear_qkv` 中，权重按 8 个 KV 组交错排列，逻辑形状为 `(8, 10, 128, 8192)`（每组包含 8 个 Q 头加 1 个 K 头加 1 个 V 头）；当训练用 TP 为 4 时，每张卡持有 `(2, 10, 128, 8192)` 的切片。若要映射到推理侧 vLLM 的 TP 为 8（期望每张卡拿到 1 组完整的 8Q+1K+1V 或按连续 `[Q, K, V]` 分块切分），桥接器必须先按 `(ng_local, nq_per_kv + 2, head_dim, hidden)` 显式切出独立的 Q、K、V 张量，再按目标 `TP_infer` 重排拼接。如果直接对扁平二维矩阵 `(2560, 8192)` 从中间一刀切两半，虽然形状碰巧对齐，但 K 与 V 权重会错位混进 Q 头，导致生成立刻坍塌为乱码。
2. **SwiGLU 门控与上投影重排**：Llama-3-70B 的前馈层中间维度为 28,672，Megatron 的 `linear_fc1` 将 Gate 与 Up 投影沿输出维拼成 `(57344, 8192)` 做列切分。在 TP 为 4 时每张训练卡持有 `(14336, 8192)`，其中前 7168 行是局部 Gate、后 7168 行是局部 Up。当映射到推理侧 TP 为 8 时，若直接把 `(14336, 8192)` 拦腰斩成两个 `(7168, 8192)` 分别发给两张推理卡，就会酿成第一张推理卡全是 Gate、第二张推理卡全是 Up 的严重事故！正确做法是先用 `chunk(2, dim=0)` 拆开还原出独立的 `gate_proj` 与 `up_proj`，各自再均分为两份，最后重新拼合为每张推理卡所需的 `(3584 Gate + 3584 Up)` 布局。
3. **PP 跨机收集与 MoE 专家重路由**：由于 Megatron 每个流水线阶段仅持有一部分 Transformer 层，桥接器（例如 verl 的 `MegatronVLLMShardingManager`）必须为推理侧建立跨 PP 阶段的集合通信路由表，逐层将对应层权重从持有它的 PP 阶段广播至全体推理副本；在 MoE 场景中，还需按照 `expert_id % EP_infer` 构造点对点发送清单，把 256 个专家精准投递到目标推理卡。

### MoE 专家并行重映射的隐藏成本：DeepEP 与双池路由对齐

对于 DeepSeek-V3-671B 这类 256 专家超大规模 MoE，专家层占据了全部 671B 参数中的约 92%（BF16 约 1.15 TiB，FP8 约 586 GiB）。训练侧为了控制 All-to-All 词元分发延迟，常将 EP 控制在 8（锁进单机 NVLink）或 16（跨 2 机高带宽 IB），并借助 PP 为 4 分摊静态显存；而在推理侧，为了在大批次预填充与低延迟解码之间取得高吞吐，越来越多团队倾向于采用类似 DeepEP 的超大专家并行（EP 等于 32 甚至 64）配合 DP 展开注意力计算（TP 降至 1）。一旦两端出现 `EP_train = 8` 到 `EP_infer = 32` 且 `TP_infer = 1` 的极端错配，同步阶段不仅要把原本集中在 8 张训练卡上的专家打散投递给 32 张推理卡，还会因为推理端单实例仅使用单张卡的 1 条 IB 轨道接收全部 4 个 PP 阶段的远端层权重而触发严重的跨机带宽瓶颈。破解之道有两条：要么在训练与推理之间优先对齐 `EP_train = EP_infer`（或让 `TP_infer` 保持 4 至 8 以并联多条 NIC 轨道），要么在桥接层引入**节点级中继汇聚（Node-level Relay Gather）**——先让同一推理节点上的 8 张卡各用 1 条 IB 轨道并行拉取不同层的远端 PP 权重，落入机内后再通过 450 GB/s NVLink 极速分发到对应专家槽位，把跨机拉层时间压缩 8 倍。

## 第 4 章 CPU 模拟器实算与 5D 并行账本

下面运行配套模拟器 [../13-hybrid-parallel/sim_parallel.py](../13-hybrid-parallel/sim_parallel.py)，用四组场景定量呈现显存墙、引擎对决、重映射矩阵与 671B MoE 5D 切分的真实代价。

### 场景一：16k 长上下文下的 Actor 显存墙

在上下文长度 16,384、微批为 1 的典型长思维链训练配置下，核算三款模型在不同并行与重算策略下的单卡显存：

```bash
$ python3 sim_parallel.py --scenario mem_wall
=== Scenario 1: Actor Training Memory Wall at Context S=16k (Full vs Selective Ckpt) ===
Case                                 Static    Activ    Total    HBM  Fit?
--------------------------------------------------------------------------
Qwen3.8-27B 8xH100 FSDP2(CP1,sel)     52.8G    70.2G   122.9G    80G   OOM
Qwen3.8-27B 8xH100 FSDP2(CP2,full)    52.8G    13.3G    66.1G    80G    OK
Llama-3-70B 64xH100 FSDP2(TP1,CP1)    18.9G   117.8G   136.8G    80G   OOM
Llama-3-70B 64xH100 FSDP2(TP4,CP2)    18.9G     3.8G    22.7G    80G    OK
Llama-3-70B 64xH100 Meg(TP4,PP2,CP2)    47.7G     3.8G    51.5G    80G    OK
DS-V3-671B 256xH200 Meg(TP4,PP4,EP8)   116.2G     5.8G   122.0G   141G    OK
```

这组显存账本清晰界定了每档硬件的物理边界：在 16k 上下文下，即使是 64 卡 H100 跑 Llama-3-70B，FSDP2 把静态权重和优化器摊薄到单卡仅 18.9 GiB，可一旦偷懒不开 TP 与 CP（`TP=1, CP=1`），仅反向激活和 FP32 词表 Logits 就狂吃 117.8 GiB，总计 136.8 GiB 瞬间击穿 80 GiB HBM；加上 `TP=4, CP=2` 与全重算后，激活被压缩 31 倍至仅 3.8 GiB，总显存轻松回落至 22.7 GiB，为共置场景留足了空间。

### 场景二：64 卡 H100 上 FSDP2 与 Megatron 综合对照

固定 Llama-3-70B（16k 上下文，全局批 256 条，映射至推理端 vLLM TP 为 8），全面对比五套 FSDP2 与 Megatron 配置的显存、PP 气泡、有效 MFU、训练步时与重映射耗时：

```bash
$ python3 sim_parallel.py --scenario fsdp2_vs_megatron
=== Scenario 2: FSDP2 vs Megatron on 64xH100 (Llama-3-70B, S=16k -> vLLM TP=8) ===
Config                     Mem(G)  PPBub%  Comm%   MFU%  Step(s)  Reshard  Total(s)
-----------------------------------------------------------------------------------
FSDP2(TP=4,CP=2,DP=8)       22.7G    0.0%   9.9%  45.0%   83.11s    0.90s    84.01s
FSDP2(TP=8,CP=1,DP=8)       22.7G    0.0%   9.6%  45.2%   82.80s    0.43s    83.22s
Megatron(TP=4,PP=2,CP=2)    51.5G    1.5%   8.4%  45.1%   83.03s    0.32s    83.35s
Megatron(TP=8,PP=2,CP=1)    35.0G    1.5%   8.1%  45.2%   82.72s    0.27s    82.99s
Megatron(TP=4,PP=4,CP=1)    38.8G    4.5%   7.4%  44.2%   84.66s    0.40s    85.06s
```

![64 卡 70B 训练：FSDP2 省显存，Megatron 重映射快三倍](assets/13-hybrid-parallel/fig-03.svg)

图 3 打破了一个常见迷思：**在 64 卡 70B 级别，FSDP2 并不比 Megatron 慢一大截**。两者在合理配置下的有效 MFU 同处 45.0% 至 45.2%，最优单步合计时间相差仅 0.23 秒（83.22 s 对比 82.99 s，差距不到 0.3%）。真正的差异落在三个工程维度上：FSDP2 单卡显存比 Megatron 低 12 至 29 GiB 且零 PP 气泡；Megatron（TP 为 8、PP 为 2）凭借无需全量 ZeRO-3 跨机聚合把重映射压至 0.27 s（比 FSDP2 TP 为 4 的 0.90 s 快 3.3 倍）；而把 Megatron 流水线盲目加深至 PP 为 4 后，气泡率涨到 4.5%，反倒把总步时拖慢到 85.06 s，成了五套方案里最慢的一组。

### 场景三：六组训练到推理拓扑重映射矩阵

保持 64 卡 H100 与 Llama-3-70B BF16（131.5 GiB），专门解剖六组常见训练到推理并行切分组合的机内 NVLink 流量、跨机 IB 流量与重映射总耗时：

```bash
$ python3 sim_parallel.py --scenario reshard_matrix
=== Scenario 3: Train->Rollout Resharding Ledger (Llama-3-70B BF16, 64xH100) ===
Case                            NVLink(G)    IB(G)  Perm(ms)  Total(s) Bottleneck
---------------------------------------------------------------------------------------------
Meg(TP8,PP1) -> vLLM(TP8)            0.0G     0.0G     14.0    0.059s HBM张量重排(QKV/MLP)
FSDP2(TP8,DP8) -> vLLM(TP8)          0.0G    14.4G      3.5    0.425s IB跨机汇聚(PP/DP/EP)
Meg(TP4,PP1) -> vLLM(TP8)          115.1G     0.0G     14.0    0.402s NVLink机内重切(TP)
FSDP2(TP4,DP16) -> vLLM(TP8)       115.1G    30.8G     14.0    0.952s IB跨机汇聚(PP/DP/EP)
Meg(TP4,PP2) -> vLLM(TP8)           57.5G     8.2G     14.0    0.317s IB跨机汇聚(PP/DP/EP)
Meg(TP2,PP4) -> vLLM(TP4)           24.7G    24.7G     28.1    0.737s IB跨机汇聚(PP/DP/EP)
```

![TP 对齐且 PP 为 1 时重映射仅 0.059 秒，错配放大 16 倍](assets/13-hybrid-parallel/fig-05.svg)

图 5 的六行账本给出了最直接的拓扑对齐法则：
1. **最优解是 TP 严格对齐且 `PP = 1`**：`Meg(TP8, PP1)` 映射到 `vLLM(TP8)` 实现零 NVLink 与零 IB 跨卡搬运，全靠 14.0 ms 本地 HBM 布局重排完成，总计仅 0.059 s。
2. **仅 TP 错配好过触发跨机 IB**：`Meg(TP4, PP1)` 到 `vLLM(TP8)` 虽然搬运了 115.1 GiB，但流量全留在 450 GB/s NVLink 内，仅耗 0.402 s；反观 `FSDP2(TP8, DP8)` 哪怕只经 IB 搬了 14.4 GiB，耗时就达到 0.425 s，验证了“机内多搬 8 倍胜过跨机少搬 1 倍”的带宽铁律。
3. **跨机 FSDP 叠加 TP 错配是稠密模型的最贵组合**：`FSDP2(TP4, DP16)` 映射到 `vLLM(TP8)` 同时触发 115.1 GiB 机内重切与 30.8 GiB 跨机聚合，耗时达 0.952 s（最优对齐的 16.1 倍）。

### 场景四：256 卡 H200 上 DeepSeek-V3-671B 的 5D 并行与 EP 重映射

将视野推向 671B 稀疏 MoE 与 256 卡 H200（141 GiB）集群（16k 上下文，全局批 512，推理采用 FP8 权重）：

```bash
$ python3 sim_parallel.py --scenario moe_5d
=== Scenario 4: DeepSeek-V3-671B 5D Parallelism & EP Reshard (256xH200 141G) ===
Case                                Mem(G)  Fit   MFU%  Step(s)  Reshard(s)
---------------------------------------------------------------------------
Meg(TP4,PP4,EP8)->vLLM(TP8,EP8)     122.0G   OK  38.4%   25.52s      1.761s
Meg(TP4,PP4,EP8)->vLLM(TP1,EP32)    122.0G   OK  38.4%   25.52s     13.394s
Meg(TP2,PP8,EP16)->vLLM(TP1,EP32)    73.9G   OK  32.2%   30.50s     15.301s
Meg(TP4,PP2,EP16)->vLLM(TP8,EP16)   134.5G  OOM  36.3%   27.04s      1.344s
```

这四行 671B MoE 数据是超大规模 RL 架构师的必读账本：
- **PP 为 2 直接撞穿 H200 显存安全线**：`Meg(TP4, PP2, EP16)` 单卡静态加激活达 134.5 GiB，突破 141 GiB 的 92% 安全阈值（129.7 GiB）触发 OOM，必须切至 `PP = 4`（122.0 GiB）才可稳跑。
- **过度加深 PP 换显存会让训练步时劣化 19.5%**：`Meg(TP2, PP8, EP16)` 虽把单卡显存压低至 73.9 GiB，但深流水线气泡叠加跨机 EP 16 All-to-All 通信，使有效 MFU 从 38.4% 跌至 32.2%，单步训练从 25.52 s 慢到 30.50 s。
- **推理端 EP 错配叠加单轨 `TP = 1` 是重映射黑洞**：同样是 `Meg(TP4, PP4, EP8)` 训练配置，若推理端对齐专家并行度为 `vLLM(TP8, EP8)`，重映射借助 8 轨 IB 仅需 **1.761 s**（占步时 6.5%）；若推理端盲目改成 `vLLM(TP1, EP32)`，不仅触发大规模跨机专家重新路由，而且每个推理实例仅有 `TP = 1` 可并发接收远端 PP 层，重映射耗时直接飙升至 **13.394 s**（高达训练步时的 52.5%！）。若业务确需高 EP 推理（如 DeepEP 32 卡大专家解码），必须在桥接层显式打通跨机多卡协同接收通道或提高训练侧 EP 与之匹配，绝不可走单卡单轨串行拉层。

## 第 5 章 引擎选型决策象限与排障实践

综合显存墙、步时效率、生态适配成本与重映射开销，我们将 FSDP2 与 Megatron 的工程选型归纳为图 6 所示的四象限决策指南。

![70B 以下优先 FSDP2 控简，百亿 MoE 与深流水交 Megatron](assets/13-hybrid-parallel/fig-06.svg)

### 五条并行配置与重映射黄金法则

1. **先过激活显存墙，再调静态分片**：面对 16k 至 32k 长思维链 OOM，首要动作应优先开启全层激活重算（Full Activation Checkpointing）并将 CP 调至 2 或 4，尽量推迟加高 PP。全重算只付出 33% 额外前向计算，就能把激活显存压低 5 倍以上，同时避免引入任何 PP 气泡与 PP 跨机塌缩重映射成本。
2. **TP 严格锁在单机 8 卡以内，并优先满足整除对齐**：训练与推理的 TP 务必均满足 $`\text{TP} \le 8`$，且尽量使 $`\text{TP}_{\text{infer}} = \text{TP}_{\text{train}}`$ 或为其整倍数（如 4 到 8），把重排流量锁死在 450 GB/s NVLink 内。
3. **小中型模型（$`\le 32\text{B}`$）与快迭代业务坚持 FSDP2**：8B、27B 稠密乃至 35B MoE 在 8 至 32 卡规模下完全无需 PP，FSDP2 零气泡、显存余量充裕、对 HuggingFace 新模型即插即用，省下的模型适配人日远大于那不到 1% 的步时差异。
4. **671B 级 MoE 优先对齐 `EP_train` 与 `EP_infer`**：MoE 90% 以上的参数都躺在专家层，只要两端 EP 相等（或满足整倍嵌套），专家权重即可机内本地移交甚至原地零搬运，直接抹除上百 GiB 的跨机 All-to-All 重映射。
5. **用分层 HSDP 控制 FSDP2 的跨机解分片半径**：当用 FSDP2 跑 64 卡或 128 卡 70B 训练时，尽量启用混合分片数据并行（HSDP，例如机内 8 卡或 16 卡做 ZeRO-3 全分片，跨组做纯 DP 梯度规约）。这样单卡静态显存依然装得下，权重同步时的 AllGather 却被严格约束在局部高速域内，把重映射时间直接压低一半以上。此外，不论选择 FSDP2 还是 Megatron，均应在跨引擎同步前保持训练端 FP32 主权重与推理端权重格式的单向只读映射，绝不把推理引擎反量化后的低精度缓冲回写覆盖训练主权重，从而守住长周期强化学习更新的数值精度底线。

### 混合并行与权重桥接排障表

| 现场症状 | 根本原因 | 诊断手段 | 修复措施 |
|---|---|---|---|
| 启用 Megatron 转 vLLM 重映射后，训练无报错但生成输出全是无意义乱码 | GQA 下的融合 QKV 交错排布拆解错误，或 SwiGLU 的 Gate 与 Up 投影在 TP 变换时未先拆开再重切 | 构造全 1 与递增索引的合成权重张量，过一遍桥接器前后对比单层注意力与 MLP 输出数值差 | 在桥接器中显式按 `(num_kv_heads, num_q_per_kv + 2, head_dim)` 维度重排 QKV，并在重新切分 TP 前独立分离 `gate_proj` 与 `up_proj` |
| 64 卡 FSDP2 跑 16k 上下文随机在长序列步报 CUDA OOM | 某一步长思维链恰好凑齐高占比 16k 样本，动态激活加词表 FP32 Logits 峰值突破 92% 水位 | 记录每步 `max_memory_allocated()` 与单微批最大总词元数（`max_tokens_per_gpu`） | 开启按词元数动态微批打包（Dynamic Batching by Token Budget）而非固定序列条数；开启 Chunked Cross-Entropy 避免整段 FP32 Logits 显存尖峰 |
| 256 卡 MoE 训练 MFU 远低于预期，且每次权重同步停顿超 10 秒 | PP 过深叠加微批数不足造成高气泡，且推理侧 `EP_infer` 与 `EP_train` 错配并使用了单轨拉层 | 使用 `nsys` 抓单步时间轴，拆分 PP 空泡、EP All-to-All 与权重同步 IB 流量占比 | 下调 PP 并利用 H200 141 GiB 显存余量收窄气泡；对齐推理与训练侧 EP 或改用多轨并行桥接接收 |

## 第 6 章 核对清单与自测题

### 上线前核对清单

- [ ] **显存安全线核验**：用 `sim_parallel.py --scenario mem_wall` 按最坏长度（如 16k 或 32k）核算静态加激活显存，确保总占用低于物理 HBM 的 92%。
- [ ] **PP 气泡与微批配比检查**：启用 PP 时，确认每步每 DP 组的微批数 $`M \ge 4 \cdot (\text{PP} - 1)`$，将理论流水线气泡压在 20% 以内（70B 建议低于 5%）。
- [ ] **桥接数值一致性单测**：在每次修改 TP、PP、EP 组合后，运行端到端前后向一致性测试，确认训练引擎与推理引擎对同一输入序列的对数概率最大误差满足 BF16 精度标准（$`< 0.02`$）。
- [ ] **重映射带宽归属审计**：确认稠密模型重映射的跨机 IB 流量占比可控，MoE 模型的 `EP_train` 与 `EP_infer` 尽可能对齐或满足整倍嵌套。
- [ ] **动态词元打包防峰值 OOM**：在长尾变长 RL 数据流中，训练侧开启按固定词元预算的序列打包（Sequence Packing），防止几条 32k 轨迹碰巧落入同一微批击穿激活显存。

### 自测题

1. **激活显存与 CP 的量化关系**：在场景一中，Qwen3.8-27B 在 8 卡 H100 上跑 16k 上下文时，`FSDP2(CP=1, selective)` 激活显存高达 70.2 GiB 触发 OOM，改为 `FSDP2(CP=2, full)` 后激活降至 13.3 GiB。请分别估算 CP 从 1 翻倍到 2 以及重算从选择性切为全重算各自贡献了多少压缩比例？
2. **机内流量与跨机流量的取舍**：在场景三的 Llama-3-70B 账本中，`Meg(TP4, PP1)` 到 `vLLM(TP8)` 搬运了 115.1 GiB 数据仅耗时 0.402 s，而 `FSDP2(TP8, DP8)` 到 `vLLM(TP8)` 只搬运了 14.4 GiB 却耗时 0.425 s。请用 H100 NVLink 与 400G IB 的物理带宽解释这一近 8 倍数据量反差。
3. **MoE 5D 切分的架构权衡**：DeepSeek-V3-671B 在 256 卡 H200 上将推理侧从 `vLLM(TP8, EP8)` 改为 `vLLM(TP1, EP32)` 时，重映射时间为何从 1.761 s 猛增至 13.394 s？如果在 180 s 的长步长异步系统中依然希望推理侧采用大 EP 架构，你会如何改造第 10 章和本章的同步桥接路径来化解这 13.4 秒的停顿？

---

[在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/13-hybrid-parallel.ipynb) · 上一章：[RL-12｜系统｜异步 Off-policy RL 系统](./12-async-offpolicy.md) · [目录](./README.md) · 下一章：[RL-14｜实战｜Agentic RL 沙箱并发调度](./14-agentic-rl-sandbox.md)
