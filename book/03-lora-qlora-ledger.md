# RL-03｜基础｜LoRA 与 QLoRA 显存账本：秩选择、NF4 反量化开销与梯度检查点取舍

> **一句话主张**：LoRA 把静态优化器显存砍掉两个数量级后，微调系统的主瓶颈立刻从参数状态转移到基座权重精度、NF4 反量化 HBM 往返与激活重算层级三者的耦合权衡上，必须按模型规模、架构形态与单卡显存边界联立算账。
>
> **阅读地图**：第 1 章确立参数高效微调的显存压缩动机与三大工程决策变量；第 2 章推导低秩旁路参数量、NF4 与双重量化精确位宽、基座跳过权重梯度的算力公式及三档梯度检查点下的反量化流量方程；第 3 章拆解 PEFT、bitsandbytes、rsLoRA、DoRA 与 Unsloth 的内核实现和 MoE 专家适配陷阱；第 4 章用 CPU 模拟器实算秩扫描、反量化步时拆解、三档重算反转拐点与四款 GPU 单卡成本矩阵；第 5 章给出超参配置红线与高频故障排查表；第 6 章提供上线核对清单、代码练习与自测题。
>
> **代码与 Colab**：配套目录 [`../03-lora-qlora-ledger/`](../03-lora-qlora-ledger/) 包含纯 Python 标准库模拟器 [`sim_lora.py`](../03-lora-qlora-ledger/sim_lora.py)、12 个单元测试 [`test_lora.py`](../03-lora-qlora-ledger/test_lora.py) 及运行说明 [`README.md`](../03-lora-qlora-ledger/README.md)。点击 [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/03-lora-qlora-ledger.ipynb) 可直接在 CPU 运行时复现本章全部表格。

## 导读：五条量化结论

1. **QLoRA 双重量化将 70B 静态显存压缩 26.2 倍，单卡 80G 即可装下**。Llama-3-70B 全量微调的未分片静态状态达 1,052.02 GiB，BF16 LoRA（全 7 线性层 `r=32`）压至 137.67 GiB，而 QLoRA 采用 4.127 bit 有效位宽（NF4 搭配 256 块 FP8 二级缩放）后仅占 40.09 GiB，叠加梯度检查点激活与系统开销后总峰值 49.64 GiB，在单张 H100 80G 或 RTX PRO 6000 96G 上均能平稳训练。
2. **MoE 架构盲目挂满全线性层会让 LoRA 参数爆炸百倍并撑爆显存**。在 Qwen3.5-35B-A3B（256 专家）上设秩 `r=64`，仅挂注意力投影（`attn_qkv_o`）只有 44.56M 可训练参数（占总参 0.127%，QLoRA 静态 17.48 GiB）；若照搬稠密模型习惯挂满 256 个专家的全部 MLP 投影（`all_linear`），可训练参数瞬间暴涨 114 倍至 5,077.73M（14.51%），光适配器优化器状态就吞掉 75 GiB，把 QLoRA 静态显存倒挂推高至 92.48 GiB。
3. **冻结基座省去了权重梯度矩阵乘，使全重算下 BF16 LoRA 比全量微调快 30%**。对冻结基座线性层而言，反向传播只需计算对输入的梯度 $`dX`$，无需计算庞大的基座权重梯度 $`dW`$，全层重算时基座算力由全量微调的 $`8N`$ 降至 $`6N`$。在 Qwen3.8-27B 单步仿真中，BF16 LoRA 步时为 13,063.3 ms，显著快于全量微调的 17,039.5 ms；同条件下 QLoRA 在片上寄存器与 SRAM 中在线反量化（仅读 0.516 B/参数的 NF4 与缩放因子，不重复读写完整 BF16 权重），3 次反量化仅多耗 103.6 ms，步时为 13,166.9 ms（相对 BF16 LoRA 仅慢 0.8%；若退回非融合 HBM 临时落盘实现则多耗 505.4 ms）。
4. **单卡显存紧约束下会出现反直觉拐点：QLoRA 选择性重算反超 BF16 LoRA 全重算逾两成**。在单张 H100 80G 上以微批 2、序列 4096 训练 Qwen3.8-27B 时，BF16 LoRA 仅基座权重就占 50.29 GiB，无重算（143.31 GiB）与选择性重算（93.31 GiB）全部 OOM，被迫开启全层重算（64.64 GiB，步时 13,063.3 ms）；QLoRA 基座仅占 12.97 GiB，省出的 37.32 GiB 空间刚好装下选择性重算（总显存 55.99 GiB，仅做 2 次反量化与 $`4.5N`$ 算力），步时压低至 9,937.4 ms，比 BF16 LoRA 快 23.9%。
5. **双重量化在 70B 模型上白省 3.07 GiB 显存且反量化耗时更低**。标准 64 块 NF4 每参数需 4.50 bit（0.5625 字节），双重量化将其压缩至 4.127 bit（0.5159 字节），使 Llama-3-70B 基座权重从 36.99 GiB 降至 33.92 GiB，同时减少了反量化阶段从 HBM 读取的缩放因子字节数。

## 第 1 章 参数高效微调的问题域与显存转移

第 1 章的账本已经证明，全量微调 27B 模型单靠静态参数和优化器状态就需要 402.33 GiB 显存，70B 模型更是突破 1,052.02 GiB。这意味着哪怕使用单价昂贵的 H100 80G，也必须动用 8 卡至 16 卡互联集群才具备开机资格。然而在大量垂直领域定制、多租户业务适配、快速消融实验以及 DPO、GRPO 的轻量微调场景中，团队往往只有单张 80G 至 180G 显卡，或者希望在同一套基座权重上同时挂载几十个不同任务的轻量适配器。

低秩适配（LoRA）与量化低秩适配（QLoRA）的核心工程思想直指全量微调的静态大头：冻结庞大的预训练基座权重 $`W_0`$，拒绝为它分配 2 字节梯度与 12 字节 FP32 AdamW 优化器状态，只在一小撮线性投影层旁边并联一对极窄的低秩矩阵 $`B A`$ 参与反向更新。

但很多工程师第一次上手 LoRA 时容易落入两个误区：第一，以为“可训练参数少了 99%，显存就会少 99%”，结果刚把序列长度拉到 4096 依然瞬间 OOM——因为**前向激活显存取决于隐藏维度与序列长度，几乎与可训练参数量无关**，反而在优化器被砍掉后变成了头号显存大头；第二，以为“QLoRA 永远比 BF16 LoRA 慢”，却忽略了在单卡显存卡壳的临界点上，4-bit 基座腾出来的几十 GiB 空间可以换掉全层梯度检查点或翻倍微批大小，反而把端到端吞吐推高。本章的目标正是把秩 $`r`$、量化位宽、反量化带宽与重算层级四者放进同一本账里联立求解。

### 1.1 LoRA 与全量微调的能力边界及遗忘特性

在敲定使用全量微调还是参数高效微调之前，必须先厘清算法表达上限与硬件预算之间的真实边界。Biderman 等人针对数学推理与代码生成开展的大规模实证研究表明，LoRA 的核心特征可以概括为“学得略少、忘得更少”（Learns Less and Forgets Less）：

- **格式对齐、角色定制与垂直指令微调**：目标任务只需激活预训练基座已具备的潜在知识与输出规范，所需权重更新矩阵的本征秩极低。在这一区间，覆盖全部线性层且秩取 16 至 64 的 LoRA 在评测分数上基本与全量微调持平，同时由于冻结了 99% 的原始参数，模型在 MMLU、常识推理等通用基准上的灾难性遗忘幅度远低于全量微调。
- **大规模新领域持续预训练与高难度推理注入**：当训练语料包含数亿乃至数十亿词元的全新专业知识（如小语种扩充、私有代码库深度掌握、复杂数学定理推导）时，低秩子空间的自由度会触及容量天花板，全量微调或超高秩适配（配合后续章节的强化学习探索）仍能拉开数个百分点的绝对优势。
- **在线强化学习中的天然双角色复用**：进入 DPO、PPO 与 GRPO 阶段后，LoRA 带来了一项额外的系统红利——只要在推理阶段调用 `disable_adapter()` 暂时关闭低秩旁路，同一份驻留显存的基座权重就能瞬间化身为冻结的 Reference 参考模型，彻底免除单独加载一份参考模型的几十 GiB 静态显存，这一技巧将在第 4 章的 DPO 显存账本中定量核算。

## 第 2 章 LoRA 与 QLoRA 的精确数学建模

### 2.1 低秩旁路参数量、缩放置信与目标层选择

对 Transformer 中任意一个维度为 $`W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}`$ 的冻结线性层，LoRA 将其前向变换改写为基座分支与低秩旁路之和：

$$
h = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}
$$

初始化时 $`A`$ 取高斯或 Kaiming 均匀随机分布，$`B`$ 严格初始化为全零矩阵，从而保证训练第 0 步时旁路输出恒为零，模型完全从预训练基座的原始分布平滑起步。当秩 $`r`$ 扩大到 64、128 甚至 256 时，传统缩放系数 $`\alpha / r`$ 会让梯度幅值随 $`r`$ 增大而衰减过快，导致大秩收敛迟钝；秩稳定低秩适配（rsLoRA）通过数学推导将缩放系数修正为 $`\alpha / \sqrt{r}`$，保证不同秩下的初始化特征方差与学习率尺度保持稳定。

单个线性层引入的可训练参数量为 $`r (d_{\text{in}} + d_{\text{out}})`$。对照 `common/rl_specs.py` 中的 Transformer 层结构，设隐藏维 $`H`$、Query 总维 $`D_q = H_q d_h`$、KV 总维 $`D_{\text{kv}} = H_{\text{kv}} d_h`$、SwiGLU 中间维 $`I`$、层数 $`L`$，三档常用目标线性层集合的总可训练参数量精确为：

$$
N_{\text{lora}} = L \cdot r \cdot \begin{cases} (H + D_q) + (H + D_{\text{kv}}), & \text{Attn Q+V} \\ 2(H + D_q) + 2(H + D_{\text{kv}}), & \text{Attn QKV+O} \\ 2(H + D_q) + 2(H + D_{\text{kv}}) + 3 E (H + I), & \text{All-Linear} \end{cases}
$$

其中稠密模型专家数 $`E = 1`$，全线性层（`all_linear`）精确覆盖每层全部 **7 个线性投影**：注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 加 SwiGLU 的 `gate_proj`、`up_proj`、`down_proj`（以 Llama-3-70B、$`r = 64`$ 为例，$`80 \times 64 \times [2(8192+8192) + 2(8192+1024) + 3(8192+28672)] = 828{,}375{,}040`$，即精确 828.38M，全书第 10 章权重同步均采用同一全 7 投影口径）；而 MoE 模型若无差别挂满全部路由专家则 $`E = N_{\text{experts}}`$（如 256），系数 $`3E = 768`$ 会瞬间让低秩参数失去“轻量”属性。

### 2.2 NF4 与双重量化的精确位宽账

QLoRA 在冻结基座 $`W_0`$ 上应用 4-bit 正态浮点（4-bit NormalFloat, NF4）分块量化。由于预训练大模型权重高度服从零均值正态分布，NF4 将 16 个 4-bit 码字严格布置在标准正态分布 $`\mathcal{N}(0, 1)`$ 的等概率分位数中心，从信息论上使相同位宽的量化均方误差最小。为了防止极值离群点拉垮整张权重矩阵的动态范围，NF4 按每 $`B_1 = 64`$ 个连续权重切块，每块独立保存一个 32 位 FP32 绝对最大值缩放因子 $`c_1`$，此时每参数的精确有效位宽为：

$$
b_{\text{NF4}} = 4 + \frac{32}{64} = 4.500\;\text{bit/param} = 0.5625\;\text{B/param}
$$

**双重量化**（Double Quantization, DQ）进一步对一级缩放因子本身做二次分块量化：把 32 位 $`c_1`$ 压成 8 位 FP8 浮点，每 $`B_2 = 256`$ 个一级缩放因子共享一个 32 位 FP32 二级缩放常数 $`c_2`$。由此得到精确位宽：

$$
b_{\text{NF4+DQ}} = 4 + \frac{8}{64} + \frac{32}{64 \times 256} = 4.126953\;\text{bit/param} \approx 0.5159\;\text{B/param}
$$

相比标准 NF4，双重量化每参数节省 0.373 bit（0.0466 字节），在 Llama-3-70B 上无损节省 3.07 GiB 显存；结合仅对 LoRA 适配器分配 16 B/param 优化器状态的静态账，单卡总静态显存为：

$$
M_{\text{static}} = \frac{N_{\text{total}} \cdot b_{\text{base}} + 16 \cdot N_{\text{lora}}}{\text{GiB}}
$$

![Llama-3-70B 静态显存压缩 26 倍：QLoRA 仅占 40.1 GiB](assets/03-lora-qlora-ledger/fig-01.svg)

### 2.3 基座跳过权重梯度与三次反量化流量模型

评估 LoRA 与 QLoRA 的训练速度，必须把**算力账**和**反量化带宽账**分开核算。

第一看算力账。在全量微调中，每个线性层前向算 $`Y = X W^T`$（$`2N`$ 浮点运算），反向要算两项：对输入激活的梯度 $`dX = dY W`$（$`2N`$）和对权重矩阵的梯度 $`dW = dY^T X`$（$`2N`$），合计 $`6N`$（开全层梯度检查点后需重算前向，升至 $`8N`$）。而在 LoRA 和 QLoRA 中，基座权重 $`W_0`$ 冻结不更新，Autograd 图彻底剪掉了 $`dW_0`$ 矩阵乘！因此冻结基座的浮点运算量大幅降低：

- **无重算（`none`）**：前向 $`2N_{\text{active}}`$ 加反向 $`dX`$ 的 $`2N_{\text{active}}`$，共 $`4.0\, N_{\text{active}}`$；
- **选择性重算（`selective`）**：只重算注意力 Softmax、Dropout 与归一化层，保留线性层输入激活，总基座算力约 $`4.5\, N_{\text{active}}`$；
- **全层梯度检查点（`full`）**：反向阶段需要完整重跑一次基座前向 $`2N_{\text{active}}`$，总基座算力升至 $`6.0\, N_{\text{active}}`$（仍比全量微调全重算的 $`8.0\, N_{\text{active}}`$ 少 25%！）。

第二看反量化带宽账。在 QLoRA 中，Tensor Core 无法直接对 NF4 码字执行矩阵乘，必须在加载权重块时查表还原为 BF16 再送入矩阵乘单元。在现代融合内核（片上寄存器与 SRAM 在线反量化，`fused_dequant=True`）中，每次反量化只需从 HBM 读取压缩后的 NF4 权重加分块缩放因子 $`b_{\text{base}}`$（约 0.516 至 0.563 字节每参数），直接在片上解压并喂给 Tensor Core，不向 HBM 回写或重复读取完整 BF16 权重（叠加查表与解包指令折损系数约 1.35 倍）；如果退回早期非融合 `bitsandbytes` 路径（`fused_dequant=False`），`dequantize_blockwise` 会把临时 BF16 权重额外落盘回 HBM，使增量 HBM 流量增加 $`2.0`$ 字节每参数（注意不再重复计入已在 `base_gemm_ms` 中核算的 cuBLAS 读 BF16 流量）。更重要的是，**梯度检查点层级直接决定每个微批要执行几次反量化**：

- `none` 与 `selective` 模式下，前向做 1 次反量化、反向求 $`dX`$ 做 1 次反量化，每微批共 **2 次**；
- `full` 模式下，反向阶段为了重建被丢弃的线性层激活必须重跑前向，导致每微批触发 **3 次**完整反量化，反量化耗时暴涨 50%！

$$
T_{\text{dequant}} = G_a \cdot k_{\text{deq}} \cdot \frac{1.35 \cdot N_{\text{active}} \cdot (b_{\text{base}} + b_{\text{temp}})}{BW_{\text{hbm}} \cdot \eta_{\text{bw}}}, \qquad k_{\text{deq}} = \begin{cases} 2, & \text{none / selective} \\ 3, & \text{full} \end{cases}
$$

其中在线片上反量化取 $`b_{\text{temp}} = 0`$（仅计 NF4 0.5 字节与缩放因子读取），非融合 HBM 临时落盘路径取 $`b_{\text{temp}} = 2.0`$ 字节每参数。

### 2.4 低秩旁路矩阵乘的算术强度与 Roofline 剖析

除了基座主矩阵乘与反量化流量，工程人员还必须看清 LoRA 低秩旁路本身为什么不能按满血 Tensor Core 算力去估耗时。设当前微批总词元数为 $`M = B \cdot T`$，目标线性层输入维度为 $`d_{\text{in}}`$、输出维度为 $`d_{\text{out}}`$，低秩维度为 $`r`$。旁路前向由两次连续矩阵乘组成：先算压缩投影 $`Z = X A^T \in \mathbb{R}^{M \times r}`$，再算扩张投影 $`Y_{\text{lora}} = Z B^T \in \mathbb{R}^{M \times d_{\text{out}}}`$。以压缩投影为例，其浮点运算量为 $`2 M d_{\text{in}} r`$，BF16 下读写张量总字节数为 $`2(M d_{\text{in}} + d_{\text{in}} r + M r)`$。由于实际训练中 $`M \gg r`$ 且 $`d_{\text{in}} \gg r`$（例如 $`M = 8192, d_{\text{in}} = 5120, r = 32`$），分母被 $`2 M d_{\text{in}}`$ 项绝对主导，压缩投影的全局算术强度化简为：

$$
I_{\text{lora-down}} = \frac{2 M d_{\text{in}} r}{2(M d_{\text{in}} + d_{\text{in}} r + M r)} \approx r
$$

这是一个极其精炼的物理结论：**LoRA 低秩旁路矩阵乘的算术强度数值上约等于秩 $`r`$ 本身**！对照 H100 SXM 约 295 FLOP/B 的 BF16 屋顶拐点，当 $`r = 16`$ 或 $`32`$ 时，旁路算术强度只有 16 至 32 FLOP/B，远在拐点左侧深处，属于典型的 HBM 带宽受限算子，外加 PyTorch 默认把 `dropout`、`A` 投影、`B` 投影与缩放加法拆成多个独立小内核发射，导致其有效算力利用率往往只有稠密主矩阵乘的三成左右（这正是 `sim_lora.py` 中对旁路分支采用 0.35 倍有效算力系数的物理依据）。同时也能推断：当每层把 `q_proj`、`k_proj`、`v_proj` 的低秩投影拼成融合内核，或者在微批前向把中间态 $`Z`$ 留在片上共享内存时，就能立竿见影地消掉旁路对 HBM 的二次读写。

![全层重算让 QLoRA 触发三次 NF4 反量化，多搬五成权重流量](assets/03-lora-qlora-ledger/fig-03.svg)

## 第 3 章 主流框架的内核优化与工程取舍

### 3.1 bitsandbytes、Paged AdamW 与融合反量化内核

QLoRA 的标准底层栈由 Hugging Face PEFT 与 `bitsandbytes` 构成。除了 NF4 与双重量化，`bitsandbytes` 还引入了两项极具工程价值的机制：
1. **8-bit 与 Paged AdamW 优化器**：通过将一阶、二阶动量分块量化至 8-bit，可以把优化器状态每参数开销从 8 字节压缩到 2 字节；同时借助 CUDA Unified Memory 实现 Paged Optimizers，当某一条极长序列突然推穿激活峰值时，驱动自动将优化器页换出到主机内存，避免训练中途 OOM 崩溃（代价是换页期间短暂降速）。
2. **自定义融合反向内核（如 Unsloth 与 Triton NF4 GEMM）**：第 2.3 节算出的非融合反量化之所以慢，是因为 `dequantize_blockwise` 把整块反量化后的 BF16 矩阵先落盘回 HBM，cuBLAS 再从 HBM 读回来，白白多跑了两趟全局显存。融合 Triton 或 CUTLASS 内核在片上共享内存与寄存器内直接完成 NF4 查表解压并送入 Tensor Core MMA 指令，同时把 LoRA 的低秩矩阵乘法和 SwiGLU、RMSNorm 梯度手工融合，单卡 QLoRA 训练吞吐可比标准 PEFT 提升 1.6 至 2.2 倍，并省去大量 PyTorch Autograd 临时中间张量。

### 3.2 选择性激活重算（SAC）的工程实现

在 PyTorch 2.x 中，已经不再需要只能二选一地开关全层梯度检查点。通过 `torch.utils.checkpoint.create_selective_checkpoint_contexts` 可以精确指定哪些算子保留输出、哪些算子反向重算：
- **保留矩阵乘输出**：`aten.mm`、`aten.bmm`、`aten.addmm` 占用了绝大部分算力和 QLoRA 反量化开销，保留它们的输入或关键输出即可避免第 3 次 NF4 反量化；
- **重算逐元素与注意力轻量态**：RMSNorm、SiLU、Dropout 与 Softmax 中间概率矩阵占用大量显存（约占总激活的 55% 至 60%），但重算浮点成本极低（只增加约 10% 至 12% 的总算力）。

正是这种精准切割，让第 4 章的模拟器算出了 QLoRA 加选择性重算反超 BF16 LoRA 全重算的反直觉拐点。

### 3.3 DoRA、多适配器服务与推理零开销合并

在生产部署侧，LoRA 具备两项全量微调难以替代的架构红利：
- **离线合并零推理开销**：训练完成后，只要对 BF16 基座执行 $`W_{\text{merged}} = W_0 + (\alpha / r) B A`$，推理阶段与原生基座完全等价，零额外延迟。注意如果训练使用的是 QLoRA，严禁直接把低秩矩阵加到反量化后精度受损的 4-bit 权重上再重新量化；规范流程是将训练好的 BF16 适配器加载到原始高精度 BF16 基座权重上执行合并，之后再按需对合并后的完整模型做 FP8 或 AWQ 推理量化。
- **动态多租户适配器路由与 DoRA 取舍**：在需要同时服务几十个垂直场景时，vLLM 与 SGLang 的 Punica/SGMV 分组矩阵乘核允许在共享同一份基座权重的前提下，单批内为不同请求并发挂载不同 LoRA 权重。至于将权重拆成幅值向量与方向矩阵的 DoRA（Weight-Decomposed LoRA），虽然在低秩下收敛质量更贴近全量微调，但每层需额外计算列范数并打破了简单的线性旁路结构，前反向吞吐通常会比标准 LoRA 再降 15% 至 25%，适合在效果遇到瓶颈时开启，不必作为首轮默认项。

### 3.4 FSDP 联合 QLoRA 跨卡分片与 MoE 挂载红线

当团队手中只有多张 24 GiB 至 48 GiB 中小显存工作站卡（如多张消费级或工作站显卡）却想微调 Llama-3-70B 时，单卡即便是 QLoRA（49.64 GiB）也装不下，必须把 QLoRA 与 PyTorch FSDP 联合使用。早期的 `bitsandbytes` 量化张量以 `uint8` 打包字节存放且附加独立的 Python 量化元数据对象，直接交给 FSDP `FULL_SHARD` 会因无法跨卡均匀切分和拼接而报错。

现代 PEFT 与 `bitsandbytes`（0.43 及以上版本）通过**统一浮点存储封装**解决了跨卡分片难题：将量化后的 4-bit 打包数据与缩放因子统一伪装并存储为 `bnb_4bit_quant_storage=torch.bfloat16`（与 LoRA 可训练参数保持一致的存储数据类型）。这样 FSDP 就可以把整张 70B 的 4-bit 量化基座像普通 BF16 权重一样按层扁平化、均分到多张卡上，前向与反向触发 All-Gather 仅搬运 4.13 bit 压缩态而非完整 16 bit 权重，不仅把单卡静态显存再除一个卡数 $`W`$，还将跨卡通信字节量直接压缩了近四倍！

面对 Qwen3.5-35B-A3B 或 DeepSeek-V3 这类细粒度 MoE 模型，绝对不能沿用稠密模型 `target_modules="all-linear"` 的习惯配置。256 个路由专家里每个专家都有 3 个投影矩阵，全挂 LoRA 不仅会让优化器显存暴涨上百倍，而且由于每个词元只激活 top-8 专家，单步中大量冷门专家分到的梯度极其稀疏，反而恶化收敛并拉低吞吐。实践中的稳健方案是：**优先仅挂 Attention 的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 以及共享专家（Shared Expert）线性层**，如果确实需要调整路由专家，也将专家层的秩压缩到极低值（如 `r=4` 或 `r=8`），同时对 `router` 门控线性层保持冻结或使用极小学习率。

## 第 4 章 CPU 模拟器实算与多卡装配矩阵

运行配套模拟器 [`../03-lora-qlora-ledger/sim_lora.py`](../03-lora-qlora-ledger/sim_lora.py)，完整输出四个核心场景的精确数字。

```bash
python3 ../03-lora-qlora-ledger/sim_lora.py --scenario all
```

### 4.1 场景一：Llama-3-70B 秩与目标层扫描及 MoE 陷阱

首先观察 Llama-3-70B 在三类目标层集合与六档秩（8 至 256）下的静态显存账，以及 Qwen3.5-35B-A3B 的对比实测：

```text
=== Scenario 1: LoRA Rank & Target Module Sweep (Llama-3-70B) ===
Target        Rank   LoRA(M)   Train%  FullFT(G)  BF16LoRA  QLoRA-DQ  Compress
------------------------------------------------------------------------------
attn_qv          8     16.38   0.023%    1052.02    131.75     34.16     30.8x
attn_qv         16     32.77   0.046%    1052.02    131.99     34.41     30.6x
attn_qv         32     65.54   0.093%    1052.02    132.48     34.90     30.1x
attn_qv         64    131.07   0.186%    1052.02    133.46     35.87     29.3x
attn_qv        128    262.14   0.371%    1052.02    135.41     37.83     27.8x
attn_qv        256    524.29   0.743%    1052.02    139.32     41.73     25.2x
attn_qkv_o       8     32.77   0.046%    1052.02    131.99     34.41     30.6x
attn_qkv_o      16     65.54   0.093%    1052.02    132.48     34.90     30.1x
attn_qkv_o      32    131.07   0.186%    1052.02    133.46     35.87     29.3x
attn_qkv_o      64    262.14   0.371%    1052.02    135.41     37.83     27.8x
attn_qkv_o     128    524.29   0.743%    1052.02    139.32     41.73     25.2x
attn_qkv_o     256   1048.58   1.485%    1052.02    147.13     49.54     21.2x
all_linear       8    103.55   0.147%    1052.02    133.05     35.46     29.7x
all_linear      16    207.09   0.293%    1052.02    134.59     37.01     28.4x
all_linear      32    414.19   0.587%    1052.02    137.67     40.09     26.2x
all_linear      64    828.38   1.173%    1052.02    143.85     46.26     22.7x
all_linear     128   1656.75   2.347%    1052.02    156.19     58.61     18.0x
all_linear     256   3313.50   4.693%    1052.02    180.88     83.29     12.6x

MoE LoRA trap (Qwen3.5-35B-A3B, r=64): attn_qkv_o=44.56M (0.127%, QLoRA static 17.48 GiB) vs all_linear(256 experts)=5077.73M (14.51%, QLoRA static 92.48 GiB)
```

![秩 r 增至 256 时：All-Linear 静态显存从 35.5 GiB 涨至 83.3 GiB](assets/03-lora-qlora-ledger/fig-02.svg)

表格给出了选秩的黄金量化区间：在 `all_linear` 下，把秩从 8 翻四倍到 32，Llama-3-70B 的 QLoRA 静态显存只从 35.46 GiB 微增到 40.09 GiB（仅多占 4.63 GiB），却换来四倍表达容量；而一旦越过 `r=64` 推到 `r=256`，可训练参数飙至 3,313.50M（占总参 4.69%），静态显存一口气涨至 83.29 GiB，直接击穿单张 H100 80G 的物理红线。因此在绝大多数指令微调和领域适配中，`all_linear` 搭配 `r=16` 至 `r=64` 是性价比最高的甜蜜带。

### 4.2 场景二：Full-FT、BF16 LoRA 与 QLoRA 步时构成拆解

对比 Qwen3.8-27B @ H100 80G 与 Llama-3-70B @ H200 141G 在全层重算、微批 2、序列 4096、梯度累积 4（每步 32,768 词元）下的完整显存与耗时账：

```text
=== Scenario 2: Full-FT vs BF16 LoRA vs QLoRA Overhead (Qwen3.8-27B on H100 SXM 80G, r=32, B=2, L=4096, GA=4, full ckpt) ===
Mode        Deq#  Base(G)  State(G)  Act(G)   Tot(G)  GEMM(ms)  Deq(ms)  Step(ms)  RelSpd
-----------------------------------------------------------------------------------------
full_ft        0     0.00    402.33    8.22   413.55   17039.5      0.0   17039.5   0.77x
bf16_lora      0    50.29      3.12    8.22    64.64   12779.7      0.0   13063.3   1.00x
qlora_nf4      3    14.14      3.12    8.22    28.49   12779.7    113.0   13176.3   0.99x
qlora_dq       3    12.97      3.12    8.22    27.32   12779.7    103.6   13166.9   0.99x

=== Scenario 2: Full-FT vs BF16 LoRA vs QLoRA Overhead (Llama-3-70B on H200 SXM 141G, r=32, B=2, L=4096, GA=4, full ckpt) ===
Mode        Deq#  Base(G)  State(G)  Act(G)   Tot(G)  GEMM(ms)  Deq(ms)  Step(ms)  RelSpd
-----------------------------------------------------------------------------------------
full_ft        0     0.00   1052.02   13.10  1068.13   44555.3      0.0   44555.3   0.76x
bf16_lora      0   131.50      6.17   13.10   153.78   33416.4      0.0   33976.6   1.00x
qlora_nf4      3    36.99      6.17   13.10    59.26   33416.4    206.2   34182.8   0.99x
qlora_dq       3    33.92      6.17   13.10    56.19   33416.4    189.1   34165.7   0.99x
```

![全重算下 LoRA 省去基座 dW 快过全量微调，片上反量化仅增 0.8%](assets/03-lora-qlora-ledger/fig-06.svg)

注意两组关键对照：
- 同样在全层重算下，BF16 LoRA 凭借跳过基座 `dW` 矩阵乘，将 Qwen3.8-27B 的主 GEMM 时间从 17,039.5 ms 压降至 12,779.7 ms（加上 283.6 ms 旁路耗时共 13,063.3 ms），相对全量微调提速 30.4%！
- 在 H100 3.35 TB/s 与 H200 4.80 TB/s 的高带宽卡上，如果采用大微批大序列（每微批 8,192 词元）配合片上寄存器与 SRAM 在线反量化，基座 GEMM 处于深算力受限区，3 次 NF4+DQ 反量化的增量 HBM 流量（103.6 ms 对比 12,779.7 ms）仅占步时的 0.8%（若使用早期非融合临时落盘实现 `fused_dequant=False`，反量化耗时增至 505.4 ms，约占 3.7%）；但在中小微批（如 `B=1, L=1024`）或低带宽卡叠加非融合内核时，由于反量化耗时与词元数无关（每微批固定搬一遍权重），而 GEMM 耗时随词元数线性缩小，反量化占比就会急剧放大！这正是线上小批跑 QLoRA 感觉明显变慢的物理真相——**提高每微批的打包词元数并启用融合反量化内核，是摊薄 QLoRA 反量化开销最立竿见影的杠杆**。

### 4.3 场景三：三档梯度检查点的反直觉反转拐点

接下来看 Qwen3.8-27B 在单张 H100 80G 上扫描三档重算层级的输出：

```text
=== Scenario 3: Gradient Checkpointing Trade-off (Qwen3.8-27B on H100 SXM 80G, r=32, B=2, L=4096, GA=4) ===
Mode       Ckpt       Deq#   Act(G)   Tot(G)  GEMM(ms)  Deq(ms)  Step(ms) Status
--------------------------------------------------------------------------------
bf16_lora  none          0    86.89   143.31    8519.8      0.0    8803.4    OOM
bf16_lora  selective     0    36.89    93.31    9584.7      0.0    9868.4    OOM
bf16_lora  full          0     8.22    64.64   12779.7      0.0   13063.3     OK
qlora_dq   none          2    86.89   105.99    8519.8     69.1    8872.5    OOM
qlora_dq   selective     2    36.89    55.99    9584.7     69.1    9937.4     OK
qlora_dq   full          3     8.22    27.32   12779.7    103.6   13166.9     OK
```

![27B 单卡 H100 反直觉拐点：QLoRA 选择性重算比 BF16 LoRA 快 24%](assets/03-lora-qlora-ledger/fig-04.svg)

这张表浓缩了本章最具工程价值的洞见。离开显存约束空谈“BF16 LoRA 比 QLoRA 快”会得出错误决策：当单卡显存被锁在 80 GiB 时，BF16 LoRA 被 50.29 GiB 基座权重死死压住，无重算（143.31 GiB）和选择性重算（93.31 GiB）全部出局，只能退而求其次开全层重算，硬吞 33% 额外前向算力，步时 13,063.3 ms；反观 QLoRA，仅占 12.97 GiB 的基座留出了整整 67 GiB 动态余量，不仅轻松装下选择性重算（55.99 GiB，余量 24 GiB），还顺带把反量化从 3 次减到 2 次（69.1 ms），最终单步仅需 9,937.4 ms，比单卡可跑的最快 BF16 LoRA 方案还快了 23.9%！

### 4.4 场景四：四款 GPU 单卡装配边界与每百万词元成本

运行 `--scenario fit_matrix`，核对四款主流加速卡在单卡微批 1、序列 4096、秩 32、全层重算下的装机上限与百万词元训练美元单价：

```text
=== Scenario 4: Single-GPU Fit Matrix (r=32, B=1, L=4096, GA=4, full ckpt) ===
GPU                Model            Mode        Mem(GiB)    HBM  Fit  Step(ms)  $/1M tok
----------------------------------------------------------------------------------------
RTX PRO 6000 96G   Qwen3-8B         bf16_lora      21.79     96  YES    3950.6 $   0.094
RTX PRO 6000 96G   Qwen3-8B         qlora_dq       10.47     96  YES    4009.4 $   0.095
RTX PRO 6000 96G   Qwen3.8-27B      bf16_lora      60.53     96  YES   12919.6 $   0.307
RTX PRO 6000 96G   Qwen3.8-27B      qlora_dq       23.21     96  YES   13113.3 $   0.311
RTX PRO 6000 96G   Qwen3.5-35B-A3B  bf16_lora      70.36     96  YES    1434.1 $   0.034
RTX PRO 6000 96G   Qwen3.5-35B-A3B  qlora_dq       21.99     96  YES    1455.7 $   0.035
RTX PRO 6000 96G   Llama-3-70B      bf16_lora     147.23     96  OOM   33602.8 $   0.798
RTX PRO 6000 96G   Llama-3-70B      qlora_dq       49.64     96  YES   34109.4 $   0.810
H100 SXM 80G       Qwen3-8B         bf16_lora      21.79     80  YES    1997.3 $   0.095
H100 SXM 80G       Qwen3-8B         qlora_dq       10.47     80  YES    2028.7 $   0.096
H100 SXM 80G       Qwen3.8-27B      bf16_lora      60.53     80  YES    6531.6 $   0.310
H100 SXM 80G       Qwen3.8-27B      qlora_dq       23.21     80  YES    6635.3 $   0.315
H100 SXM 80G       Qwen3.5-35B-A3B  bf16_lora      70.36     80  YES     725.0 $   0.034
H100 SXM 80G       Qwen3.5-35B-A3B  qlora_dq       21.99     80  YES     736.6 $   0.035
H100 SXM 80G       Llama-3-70B      bf16_lora     147.23     80  OOM   16988.3 $   0.806
H100 SXM 80G       Llama-3-70B      qlora_dq       49.64     80  YES   17259.2 $   0.819
H200 SXM 141G      Qwen3-8B         bf16_lora      21.79    141  YES    1997.3 $   0.122
H200 SXM 141G      Qwen3-8B         qlora_dq       10.47    141  YES    2019.2 $   0.123
H200 SXM 141G      Qwen3.8-27B      bf16_lora      60.53    141  YES    6531.6 $   0.399
H200 SXM 141G      Qwen3.8-27B      qlora_dq       23.21    141  YES    6604.0 $   0.403
H200 SXM 141G      Qwen3.5-35B-A3B  bf16_lora      70.36    141  YES     725.0 $   0.044
H200 SXM 141G      Qwen3.5-35B-A3B  qlora_dq       21.99    141  YES     733.1 $   0.045
H200 SXM 141G      Llama-3-70B      bf16_lora     147.23    141  OOM   16988.3 $   1.037
H200 SXM 141G      Llama-3-70B      qlora_dq       49.64    141  YES   17177.4 $   1.048
B200 SXM 180G      Qwen3-8B         bf16_lora      21.79    180  YES     877.9 $   0.077
B200 SXM 180G      Qwen3-8B         qlora_dq       10.47    180  YES     891.1 $   0.079
B200 SXM 180G      Qwen3.8-27B      bf16_lora      60.53    180  YES    2871.0 $   0.253
B200 SXM 180G      Qwen3.8-27B      qlora_dq       23.21    180  YES    2914.4 $   0.257
B200 SXM 180G      Qwen3.5-35B-A3B  bf16_lora      70.36    180  YES     318.7 $   0.028
B200 SXM 180G      Qwen3.5-35B-A3B  qlora_dq       21.99    180  YES     323.5 $   0.029
B200 SXM 180G      Llama-3-70B      bf16_lora     147.23    180  YES    7467.3 $   0.658
B200 SXM 180G      Llama-3-70B      qlora_dq       49.64    180  YES    7580.8 $   0.668
```

![四款加速卡单卡装配上限：QLoRA 让 70B 跑进 80G，B200 才装 BF16](assets/03-lora-qlora-ledger/fig-05.svg)

跨卡对照揭示了清晰的选卡法则：
- **单卡 70B 装机线**：RTX PRO 6000 96G、H100 80G 与 H200 141G 全部装不下 Llama-3-70B 的 BF16 LoRA（147.23 GiB），必须走 QLoRA（49.64 GiB）；B200 180G 是唯一能单卡直接跑通 70B BF16 LoRA 的卡型，且以 $0.658 每百万词元击败所有竞品（比 H100 QLoRA 的 $0.819 便宜 19.7%，速度快 2.3 倍）。
- **MoE 性价比王者**：挂上 `attn_qkv_o` 避开专家膨胀后，Qwen3.5-35B-A3B 在单张 RTX PRO 6000 96G 或 H100 80G 上每百万词元训练成本仅需 $0.034 至 $0.035，比同级别稠密 27B 模型便宜近九成。

## 第 5 章 超参配置指南与常见故障排查

### 5.1 LoRA 与 QLoRA 生产配置黄金法则

1. **目标层优先全线性层，秩从 16 或 32 起步**：大量实证表明，在相同可训练参数预算下，挂 `all_linear` 配低秩（`r=16`）几乎全面胜过只挂 `attn_qv` 配高秩（`r=128`）。对于新任务首选 `all_linear`（MoE 改用 `attn_qkv_o` 加共享专家）、`r=32`、`alpha=64`（若 `r >= 64` 开启 `use_rslora=True`）。
2. **学习率比全量微调放大 5 至 10 倍**：全量微调常用学习率区间为 $`5 \times 10^{-6}`$ 至 $`2 \times 10^{-5}`$，而 LoRA 仅更新低秩旁路，学习率通常需要抬升至 $`1 \times 10^{-4}`$ 至 $`3 \times 10^{-4}`$（QLoRA 略低，常取 $`1 \times 10^{-4}`$ 至 $`2 \times 10^{-4}`$）。若照搬全量微调学习率，Loss 曲线会缓慢停滞造成欠拟合。
3. **打包填满微批词元，严防小微批放大反量化比例**：跑 QLoRA 时优先结合第 2 章的 BFD 序列打包，让单微批词元数至少达到 4,096 或 8,192，使计算量远超单次 NF4 反量化耗时；同时在显存余量超过 25 GiB 时，优先测试选择性重算替代全层重算，直接省掉第 3 次反量化。
4. **长上下文微调必须同步收口激活与大词表峰值**：当训练序列长度从 4k 拉长到 16k 甚至 32k 时，即便 QLoRA 把 27B 基座压到了 12.97 GiB，激活检查点也会随序列长度线性翻倍至 32 GiB 以上；如果同时忘了开启第 1 章提到的分块交叉熵，248k 大词表在 32k 序列下光单样本 Logits 峰值就会独自飙到 59.2 GiB，瞬间把整张 H100 撑爆。因此在 16k 及以上长序列 LoRA 微调中，**QLoRA 基座压缩、全层梯度检查点、分块线性交叉熵与 FlashAttention 变长打包**四项必须联手开启，缺一不可。
5. **慎用全量解冻 Embedding 与 LM-Head，按需采用非对称学习率**：部分中文或小语种微调方案会顺手把词嵌入层 `embed_tokens` 与输出头 `lm_head` 加入 `modules_to_save` 全量解冻，却忘记给这两张巨型矩阵记显存账。对 Qwen3.8-27B（词表 248,320，隐藏维 5120）而言，单张 `lm_head` 就有 1.27B 参数，两张不共享矩阵合计 2.54B 参数，全量解冻的 AdamW 状态立刻暴增 37.9 GiB——直接超过了整个 27B QLoRA 其余全部显存之和！除非向词表新增了大量未登录特殊词元，否则应保持嵌入层冻结，或者仅对新增词元行做局部梯度更新。此外，理论分析（LoRA+）表明矩阵 $`B`$ 与矩阵 $`A`$ 具有不同的特征学习尺度，将 $`B`$ 的学习率设为 $`A`$ 的 8 至 16 倍（无需增加任何显存与算力开销）往往能把收敛速度再提升 1.3 至 1.8 倍。

### 5.2 高频故障现象与排障对照表

| 线上现象 | 根因定位 | 诊断判据 | 解决方案 |
|---|---|---|---|
| 单卡跑 35B MoE QLoRA 意外爆显存超 90 GiB | `target_modules="all-linear"` 给 256 专家全挂了适配器 | `print_trainable_parameters()` 显示可训练参数超过 5% | 将目标层改为 `q_proj`、`k_proj`、`v_proj`、`o_proj` 及共享专家，或把专家秩压到 4 |
| QLoRA 训练速度只有 BF16 LoRA 的一半以下 | 微批词元过小导致每步反复反量化，或开启了全层重算叠加慢速非融合内核 | `nsys` 显示 `dequantize_blockwise` 耗时占比超过 30% | 开启 BFD 打包放大微批有效词元，切用选择性重算或引入融合 Triton 内核 |
| 合并 QLoRA 权重后模型评测掉点严重、胡言乱语 | 把 BF16 适配器直接合并进反量化后的 4-bit 权重并二次量化 | 对比合并前挂载适配器推理与合并后推理的 PPL 差异超过 0.3 | 重新加载原始高精度 BF16 基座权重执行 `merge_and_unload()`，再单独做推理量化 |
| LoRA 训练初期 Loss 剧烈震荡或直接 `NaN` | `bnb_4bit_compute_dtype` 误设成 FP16 导致激活溢出，或学习率过高 | `torch.isnan(loss)` 出现在前 50 步且梯度范数突增 | 强制锁定计算精度为 BF16（`bnb_4bit_compute_dtype=torch.bfloat16`），加长 warmup 并设 `max_grad_norm=1.0` |
| 增大秩 `r` 从 16 到 128 后效果不升反降 | 沿用传统 `alpha / r` 缩放导致大秩有效更新步长过小，或数据量太小过拟合 | 观察不同秩下首 100 步梯度范数是否成反比缩小 | 开启 rsLoRA（缩放改为 `alpha / sqrt(r)`），或对小数据集补充 `lora_dropout=0.05` |
| 多卡 DDP 跑 QLoRA 报错设备不匹配或挂起 | 量化加载时误设 `device_map="auto"` 把模型切跨了多张卡 | 进程日志显示单进程在多张卡上占用显存 | 分布式训练中固定 `device_map={"": local_rank}`，严禁 `auto` 自动跨卡切分 |

## 第 6 章 上线前核对清单、代码练习与自测

### 6.1 上线前核对清单

| 检查项 | 验收标准 |
|---|---|
| 可训练参数核验 | 启动日志已打印 `trainable_params` 与占比；稠密模型约 0.3% 至 1.5%，MoE 模型严格规避 256 专家膨胀 |
| 量化精度校验 | QLoRA 已显式开启 `bnb_4bit_quant_type="nf4"`、`bnb_4bit_use_double_quant=True` 与 `compute_dtype=bfloat16` |
| 重算层级寻优 | 已在目标显存上限内对比 `selective` 与 `full` 重算，确认未在余量充裕时白白触发第 3 次反量化 |
| 微批词元密度 | 已配合序列打包保证单微批词元数不低于 4,096，使反量化耗时占比控制在 10% 以内 |
| 合并一致性校验 | 适配器已合并回原始 BF16 基座，合并前后在同一 20 条验证提示上的前向 Logits 最大误差低于 $`10^{-2}`$ |
| 学习率重校准 | 已将学习率从全量微调口径抬升至 LoRA 推荐区间，并配置 3% 至 5% 线性 Warmup |

### 6.2 代码练习

在 [`../03-lora-qlora-ledger/`](../03-lora-qlora-ledger/) 目录下运行测试与四类模拟器场景，尝试切换 `--model qwen3.5-35b-a3b` 和 `--gpu b200-180g` 检验单卡装配线的移动：

```bash
cd ../03-lora-qlora-ledger
python3 -m unittest test_lora.py -v
python3 sim_lora.py --scenario all
python3 sim_lora.py --scenario rank_sweep --model qwen3.8-27b
python3 sim_lora.py --scenario qlora_overhead --model llama3-70b --gpu b200-180g
python3 sim_lora.py --scenario checkpoint --model qwen3.8-27b --gpu h100-80g
python3 sim_lora.py --scenario fit_matrix
```

### 6.3 自测题

**1. 为什么在同样开启全层梯度检查点时，BF16 LoRA 的单步速度比全量微调快约 30%？**

- 全量微调每层反向传播必须同时执行对输入激活求梯度 $`dX`$（$`2N`$）和对权重矩阵求梯度 $`dW`$（$`2N`$），叠加前向与重算前向共消耗 $`8N`$ 浮点运算。
- BF16 LoRA 冻结了基座权重 $`W_0`$，反向传播只需算 $`dX`$ 把梯度传给前一层和低秩旁路，彻底省掉了庞大的基座 $`dW`$ 矩阵乘，总基座算力压降至 $`6N`$（省去 25% 算力）。在 Qwen3.8-27B 单步实算中，步时从 17,039.5 ms 降至 13,063.3 ms，实测快约 30%。

**2. 为什么在单张 H100 80G 上微调 Qwen3.8-27B（微批 2，序列 4096）时，QLoRA 反而可以跑得比 BF16 LoRA 更快？**

- BF16 LoRA 基座就占掉 50.29 GiB 显存，仅剩不到 30 GiB 给激活和框架开销，选择性重算（总计 93.31 GiB）直接 OOM，只能被迫开启全层重算（64.64 GiB，步时 13,063.3 ms）。
- QLoRA 双重量化把基座压到 12.97 GiB，释放出 37.32 GiB 宝贵显存，刚好能开启选择性重算（总计 55.99 GiB），不仅将基座算力从 $`6.0N`$ 降回 $`4.5N`$，还把反量化次数从 3 次减到 2 次（69.1 ms），总步时降至 9,937.4 ms，比单卡可运行的 BF16 LoRA 快 23.9%。

**3. 解释为什么对 Qwen3.5-35B-A3B 这类 MoE 模型挂 `all_linear`（`r=64`）会导致 QLoRA 静态显存反超单卡 H100 80G 上限？**

- Qwen3.5-35B-A3B 每层拥有 256 个路由专家，每个专家含 3 个 MLP 线性投影。全挂 `r=64` 时，40 层累积的可训练低秩参数高达 5,077.73M（占总参 14.51%）。按每可训练参数 16 字节 AdamW 静态状态计，仅适配器优化器与梯度就吞掉约 75.66 GiB，叠加 16.82 GiB 量化基座后总静态显存飙至 92.48 GiB，直接突破 80 GiB HBM 红线。改用仅挂 `attn_qkv_o` 后可训练参数骤降至 44.56M，静态显存回归 17.48 GiB。

**4. 为什么在 Qwen3.8-27B 的 QLoRA 训练中顺手把 `embed_tokens` 和 `lm_head` 加入 `modules_to_save` 会导致显存暴增？**

- Qwen3.8-27B 词表高达 248,320、隐藏维为 5120，单张词表投影矩阵就包含 $`248{,}320 \times 5120 \approx 1.27\;\text{B}`$ 参数，输入输出两张不共享矩阵合计 2.54B 参数。全量解冻后按 16 字节每参数的 FP32 AdamW 状态计算，仅这两层就会新增约 37.9 GiB 静态显存，直接超过整个 27B QLoRA 其余全部显存之和（27.32 GiB）。除非确需扩充大量全新特殊词元，否则应保持词表矩阵冻结，或只对新增词元行单独计算梯度。

### 6.4 下一步

至此，我们已经完整打通了单卡与多卡监督微调的三大基础地盘：全局显存算力账本（RL-01）、零浪费序列打包与变长掩码（RL-02）以及低秩量化微调取舍（RL-03）。接下来，训练进入价值对齐阶段——如何超越纯模仿学习，让模型基于成对的人类或自动偏好反馈区分优劣回复？下一章 [RL-04｜算法｜偏好对齐与 DPO 家族：参考模型显存、长度偏置、IPO 与 SimPO 对照](./04-dpo-preference.md) 将从 Bradley-Terry 模型与 KL 约束闭式解出发，定量剖析参考模型显存账、似然坍塌、长度偏置以及 DPO、IPO、SimPO 四大算法的梯度动力学差异。

## 参考文献

[1] Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. <https://arxiv.org/abs/2106.09685>

[2] Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023. <https://arxiv.org/abs/2305.14314>

[3] Kalajdzievski. A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (rsLoRA). 2023. <https://arxiv.org/abs/2312.03732>

[4] Liu et al. DoRA: Weight-Decomposed Low-Rank Adaptation. ICML 2024. <https://arxiv.org/abs/2402.09353>

[5] Biderman et al. LoRA Learns Less and Forgets Less. TMLR 2024. <https://arxiv.org/abs/2405.09673>

[6] Hugging Face PEFT & bitsandbytes Documentation. <https://huggingface.co/docs/peft>

---

[在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/03-lora-qlora-ledger.ipynb) · 上一章：[RL-02｜基础｜SFT 数据打包与损失掩码：序列拼接、Padding 浪费与 FlashAttention 变长掩码](./02-sft-packing-mask.md) · 下一章：[RL-04｜算法｜偏好对齐与 DPO 家族：参考模型显存、长度偏置、IPO 与 SimPO 对照](./04-dpo-preference.md) · [目录](./README.md)
