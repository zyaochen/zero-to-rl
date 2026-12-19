# RL-01｜基础｜后训练账本：SFT、DPO、PPO 与 GRPO 的显存和算力全景

> **一句话主张**：后训练系统的集群定容与吞吐规划必须围绕显存静态角色数、动态词表与 KV 峰值、在线采样长尾耗时三条物理红线建立统一账本，才能在开机之前精确回答最小卡数、瓶颈归属与训练预算。
>
> **阅读地图**：第 1 章确立后训练四大范式的问题边界与全书共享模型和硬件基线；第 2 章推导静态参数、激活、大词表 Logits 尖峰与 Rollout KV Cache 的显存公式及单步时间方程；第 3 章拆解主流框架（verl、OpenRLHF、TRL、DeepSpeed ZeRO 与 FSDP）如何通过角色共置、分块交叉熵与参数卸载化解显存与通信矛盾；第 4 章用 CPU 模拟器实算五款稠密与 MoE 模型及四款 GPU 的定量账本；第 5 章给出关键超参调优准则与典型 OOM 或吞吐骤降故障排查表；第 6 章提供上线前核对清单、配套练习与自测题。
>
> **代码与 Colab**：配套目录 [`../01-posttrain-ledger/`](../01-posttrain-ledger/) 包含纯 Python 标准库模拟器 [`sim_ledger.py`](../01-posttrain-ledger/sim_ledger.py)、12 个物理不变量单元测试 [`test_ledger.py`](../01-posttrain-ledger/test_ledger.py) 及运行说明 [`README.md`](../01-posttrain-ledger/README.md)，共享基线位于 [`../common/rl_specs.py`](../common/rl_specs.py)。点击 [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/01-posttrain-ledger.ipynb) 可直接在 CPU 运行时复现本章全部计算表格。

## 导读：五条量化结论

1. **静态显存由驻留角色数严格翻倍**。在 BF16 混合精度搭配 FP32 AdamW 优化器的标准配置下，每可训练参数占 16 字节，每冻结推理参数占 2 字节。SFT 单参数静态占用为 16 字节，DPO 与 GRPO 因常驻参考模型升至 18 字节，PPO 同时持有策略网络、价值网络、参考模型与奖励模型四个副本，单参数高达 36 字节，是 GRPO 的整整 2 倍。对 27B 模型而言，PPO 未分片静态状态达 905.2 GiB，70B 模型达 2,367.0 GiB。
2. **大词表模型在未分块交叉熵下极易被 Logits 尖峰击穿显存**。Qwen3.8-27B 与 Qwen3.5-35B-A3B 拥有 248,320 词表，在序列长度 2560、微批大小 2 时单次 FP32 Logits 及其反向缓冲尖峰就达 9.47 GiB；DPO 将正负样本拼成双倍微批，Logits 峰值飙升至 18.95 GiB，直接让 8 卡 H100 80G 上的 27B 模型以 86.93 GiB 触发显存溢出，而开启分块交叉熵即可将该项压低至八分之一并顺利装下。
3. **在线强化学习的端到端耗时有近八成消耗在自回归采样阶段**。在 8 卡 H100 上对 Qwen3.8-27B 执行 64 题、每题 512 提示词元与 2048 回复词元的单步迭代，SFT 只需 10.65 秒，DPO 需 25.37 秒；进入在线采样后，PPO（每题 1 条回复）暴涨至 124.84 秒，GRPO（每题 8 条回复）高达 527.60 秒，其中 Rollout Decode 阶段独自消耗 409.30 秒，占单步总时长的 77.7%，单步集群成本达 $3.2828。
4. **混合专家架构在后训练阶段呈现静态显存与有效算力的剧烈背离**。静态权重、优化器状态与权重同步通信量全部由总参数量决定，而前反向浮点运算量与单步 Decode 读权重量只由激活参数量决定。Qwen3.5-35B-A3B 总参数 35B 大于 Qwen3.8-27B，其 PPO 静态状态达 1,173.5 GiB（超出 27B 的 905.2 GiB），但每词元重算训练浮点运算仅 24.0 GFLOP，只有 27B（216.0 GFLOP）的九分之一。
5. **大显存新代际加速卡通过压低最小起步卡数显著降低预算**。为 Qwen3.8-27B 配置 500 步 GRPO 训练任务时，H100 80G 需至少 8 卡起步（总预算 $932.73），而 B200 180G 凭借 180 GiB HBM 与 8.00 TB/s 带宽仅需 4 卡即可装载并完成迭代，单步缩短至 254.99 秒，500 步预算降至 $736.63，反超 H100 成为单步成本最优解。

## 第 1 章 后训练问题域与统一坐标系

预训练阶段只解决一个系统问题：将固定长度的文本块连续送入单一策略网络，最大化集群的矩阵乘利用率。进入后训练阶段后，工程图景发生根本变化。团队不再面对单一的前反向流水线，而是要在同一套 GPU 集群上同时调度多种角色模型、处理高度不均匀的思维链长度分布，并在带宽受限的自回归采样与算力受限的梯度更新之间反复切换。

如果在启动实验之前没有一本清晰的显存与算力账本，研发团队就会陷入反复试错：误把 SFT 时代的卡数估算直接套用到 PPO 导致初始化阶段即刻 OOM；看到训练阶段 GPU 利用率高达 95% 就以为集群运行高效，却忽略整个训练步有四分之三的时间都在等待单条极长推理样本完成自回归解码；或者盲目把 GRPO 的组采样大小从 8 翻倍到 32，让训练预算在毫无预警的情况下膨胀四倍。

### 1.1 四大后训练范式的系统轮廓

当前工业界与开源社区主流的大模型后训练路径可以归结为四个核心范式：监督微调（SFT）、直接偏好优化（DPO）、组相对策略优化（GRPO）以及近端策略优化（PPO）。从系统工程视角审视，这四类算法最本质的差异体现在两个维度：**显存中必须同时维护几份完整模型状态**，以及**训练样本来自离线数据集还是在线自回归采样**。

- **SFT** 延续预训练的离线监督范式，全链路只有一份可训练的策略模型（Policy），数据经打包后直接做一次前向和一次反向传播，没有参考模型，也没有在线推理引擎。
- **DPO** 利用闭式奖励重参数化绕过了显式奖励模型与在线采样，但标准形式需要常驻一份冻结的参考模型（Reference）提供基准对数概率，同时每条样本包含优选与劣选两条完整序列，微批内的词元吞吐与激活峰值翻倍。
- **GRPO** 面向数学、代码与可验证推理任务，彻底移除了与策略同尺寸的价值网络（Critic）和神经奖励模型，改用同一提示词下采样 $`G`$ 条回复的组内相对得分计算优势值。它把静态显存压回与 DPO 持平的水平，代价是将在线采样与对数概率评分的序列数量放大 $`G`$ 倍。
- **PPO** 是通用强化学习的完整形态，在不共享骨干网络的标准实现中同时包含两份可训练网络（Policy 与 Critic）以及两份冻结网络（Reference 与 Reward Model），每步既要在线生成回复，又要执行多轮前向评分和双网络反向更新。

![后训练数据流全景：采样、评分与更新在四类模型间循环流转](assets/01-posttrain-ledger/fig-06.svg)

如上图所示，在线 RL 系统构成一个由采样生成、评分锚定、优势估计、反向更新和权重同步组成的循环数据流。与离线训练最大的不同在于，反向更新刚一结束，策略网络更新后的全部 BF16 参数必须尽快广播给 Rollout 推理引擎，才能开启下一轮在策略（On-Policy）采样。这条权重回传边成为连接训练引擎与推理引擎的关键耦合点。

### 1.2 全书共享的模型与硬件基线

为了保证全书 18 章所有数值推导、模拟器输出与架构选型口径高度一致，仓库在 [`../common/rl_specs.py`](../common/rl_specs.py) 中固化了 5 款代表性语言模型与 4 款主流加速卡的物理参数。后续所有章节的仿真器都将直接导入这份规格表。

| 模型名称 | 架构类型 | 总参数 (B) | 激活参数 (B) | 层数 | 隐藏维 | Q 头数 | KV 头数 | 头维度 | 词表大小 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 稠密 GQA | 8.19 | 8.19 | 36 | 4096 | 32 | 8 | 128 | 151,936 |
| Qwen3.8-27B | 稠密 GQA | 27.00 | 27.00 | 64 | 5120 | 24 | 4 | 256 | 248,320 |
| Qwen3.5-35B-A3B | MoE (256 选 8) | 35.00 | 3.00 | 40 | 2048 | 16 | 2 | 256 | 248,320 |
| Llama-3-70B | 稠密 GQA | 70.60 | 70.60 | 80 | 8192 | 64 | 8 | 128 | 128,256 |
| DeepSeek-V3-671B | MoE (256 选 8) | 671.00 | 37.00 | 61 | 7168 | 128 | 128 | 128 | 129,280 |

硬件基线涵盖从单机工作站卡到旗舰机柜集群的四档典型 GPU：

| 加速卡型号 | 单卡 HBM (GiB) | HBM 带宽 (TB/s) | BF16 稠密算力 (TFLOPS) | FP8 算力 (TFLOPS) | 机内互联 (GB/s) | 跨机 IB 带宽 (GB/s) | 参考单价 (美元/小时) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 96G | 96 | 1.792 | 500 | 1000 | 64 | 25 | $1.40 |
| H100 SXM 80G | 80 | 3.350 | 989 | 1979 | 450 | 50 | $2.80 |
| H200 SXM 141G | 141 | 4.800 | 989 | 1979 | 450 | 50 | $3.60 |
| B200 SXM 180G | 180 | 8.000 | 2250 | 4500 | 900 | 100 | $5.20 |

注意两点口径约定：第一，显存容量统一使用二进制单位 GiB（$`1\;\text{GiB} = 1024^3\;\text{B}`$），带宽与浮点运算遵循厂商十进制规范 TB/s、GB/s 与 TFLOPS（$`10^{12}`$）；第二，DeepSeek-V3-671B 采用多头潜在注意力（MLA），每层仅缓存 576 维低秩潜向量（$`d_c = 512`$ 压缩潜向量加 $`d_R = 64`$ 解耦 RoPE 维度），全书共享基线 [`../common/rl_specs.py`](../common/rl_specs.py) 直接按 MLA 口径计算其 BF16 KV 占用，即 $`61 \times 576 \times 2 = 70{,}272\;\text{B/tok} = 68.6\;\text{KiB/tok}`$，大幅低于按 128 头标准 MHA 折算的 3,904.0 KiB/tok。

## 第 2 章 显存与算力的精确数学建模

构建后训练账本，需要将单卡峰值显存拆分为互不重叠的四个加项，并将单步墙钟时间拆分为串行推进的五个阶段。每项都必须有闭合解析式，才能直接放进模拟器做跨卡与跨模型扫参。

### 2.1 静态模型状态与 ZeRO 分片公式

在 BF16 混合精度训练搭配标准 FP32 AdamW 优化器的设定下，单个可训练参数在未分片（ZeRO-0）时占据 16 字节静态显存：2 字节 BF16 前向权重、2 字节 BF16 梯度、4 字节 FP32 主权重副本（Master Weight）、4 字节一阶动量 $`m`$ 与 4 字节二阶动量 $`v`$。在 $`W`$ 张 GPU 构成的数据并行组中，DeepSpeed ZeRO 三个分片阶段（或对应的 PyTorch FSDP 策略）把单卡每可训练参数的静态字节数 $`b_{\text{train}}(s, W)`$ 逐级摊薄：

$$
b_{\text{train}}(s, W) = \begin{cases} 16, & s = 0 \text{（无分片）} \\ 4 + \dfrac{12}{W}, & s = 1 \text{（分片优化器状态）} \\ 2 + \dfrac{14}{W}, & s = 2 \text{（分片优化器与梯度）} \\ \dfrac{16}{W}, & s = 3 \text{（全参数、梯度与优化器分片）} \end{cases}
$$

冻结模型（参考模型与奖励模型）只执行前向推理，不需要梯度和优化器状态，单参数仅占 2 字节 BF16 权重。当启用 ZeRO-3 且开启冻结权重分片（`shard_frozen=True`）时，其单卡静态字节数为 $`2 / W`$，否则为完整的 2 字节。设模型总参数量为 $`N_{\text{total}}`$，某范式持有 $`C_{\text{train}}`$ 份可训练副本与 $`C_{\text{frozen}}`$ 份冻结副本，则单卡静态显存为：

$$
M_{\text{static}} = \frac{N_{\text{total}}}{\text{GiB}} \left( C_{\text{train}} \cdot b_{\text{train}}(s, W) + C_{\text{frozen}} \cdot \frac{2}{W_{\text{froz}}} \right)
$$

其中当 $`s = 3`$ 且分片冻结模型时 $`W_{\text{froz}} = W`$，其余情况为 1。将四种范式的副本数代入即可一目了然地看出静态显存的阶梯跃迁：SFT 为 $`(1, 0)`$ 共 16 字节，DPO 与 GRPO 为 $`(1, 1)`$ 共 18 字节，PPO 为 $`(2, 2)`$ 共 36 字节。

![PPO 静态显存是 GRPO 两倍：四角色驻留使单参数达 36 字节](assets/01-posttrain-ledger/fig-01.svg)

### 2.2 动态峰值：激活值、大词表 Logits 与 Rollout KV

静态状态之外，决定系统是否 OOM 的另一大杀手是动态临时显存，它由训练阶段的前向激活、LM-Head 词表 Logits 尖峰以及采样阶段的 Rollout KV Cache 共同决定。

首先看 Transformer 激活显存。设微批大小为 $`B_{\text{eff}}`$（注意 DPO 将优选与劣选回复拼入同一前向，有效微批为 $`2B`$）、序列总长 $`T = L_p + L_r`$、隐藏层维度 $`H`$、层数 $`L`$、张量并行度 $`p_{\text{tp}}`$。参考 Megatron 选择性激活重算推导，单层标准 Transformer 块在不做重算时需要保存约 $`34 B_{\text{eff}} T H`$ 字节的中间激活（含注意力输入、QKV 投影、Softmax 统计量及 SwiGLU 中间态）；开启全层梯度检查点（Gradient Checkpointing）后，跨 $`L`$ 层仅保留每层入口张量（每层 $`2 B_{\text{eff}} T H`$ 字节），外加反向重算时同时活跃的 1 层完整工作区：

$$
M_{\text{act}} = \begin{cases} \dfrac{34\, B_{\text{eff}} T H L}{p_{\text{tp}} \cdot \text{GiB}}, & \text{无重算} \\[10pt] \dfrac{2\, B_{\text{eff}} T H L + (34\, B_{\text{eff}} T H) / p_{\text{tp}}}{\text{GiB}}, & \text{开启梯度检查点} \end{cases}
$$

其次是极易被传统公式遗漏的 **LM-Head 词表 Logits 尖峰**。交叉熵损失为了数值稳定通常在 FP32 下计算，未分块时前向输出张量形状为 `[B_eff, T, V]`（每元素 4 字节），反向梯度与 Softmax 归一化临时缓冲会再引入一倍峰值，合计约 8 字节每元素：

$$
M_{\text{logits}} = \frac{8 \cdot B_{\text{eff}} \cdot T \cdot V}{\text{GiB}}
$$

现代中文与多语种大模型的词表已从 Llama 2 时代的 32k 扩张至 152k 乃至 248k。当 $`V = 248{,}320`$、$`T = 2560`$、$`B_{\text{eff}} = 4`$（DPO 微批 2 的双倍序列）时，光这一个张量就会吞掉 18.95 GiB 显存，甚至超过了 8 卡分片后的全部冻结参考模型权重。

第三项是 Rollout 推理阶段的 KV Cache。每条序列每词元的 BF16 KV 占用由层数 $`L`$、KV 头数 $`H_{\text{kv}}`$ 与头维度 $`d_h`$ 精确确定：

$$
b_{\text{kv}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot 2 = 4 L H_{\text{kv}} d_h \quad (\text{B/tok})
$$

对于采用 MLA 低秩 KV 压缩的架构（如 DeepSeek-V3-671B，每层潜向量维度 $`d_{\text{latent}} = 576`$），上式中的 $`2 H_{\text{kv}} d_h`$ 替换为单层潜向量维度，BF16 口径下为 $`b_{\text{kv}} = 2 L d_{\text{latent}} = 68.6\;\text{KiB/tok}`$。若共置模式下单卡采样阶段同时承载 $`S_{\text{gpu}} = B \cdot G`$ 条序列，则 KV 峰值为 $`M_{\text{kv}} = S_{\text{gpu}} \cdot T \cdot b_{\text{kv}} / \text{GiB}`$。由于同卡共置（Colocated）架构中采样阶段与反向训练阶段在时间上错峰执行，采样结束释放 KV 池后再进入反向传播，因此单卡动态显存峰值取两阶段较大者，再叠加约 3.5 GiB 的 CUDA 上下文与 NCCL 通信缓冲基线 $`M_{\text{sys}}`$：

$$
M_{\text{peak}} = M_{\text{static}} + \max(M_{\text{act}} + M_{\text{logits}},\; M_{\text{kv}}) + M_{\text{sys}}
$$

### 2.3 单步墙钟时间方程与长尾放大因子

建立时间账必须把在线强化学习与离线微调放到同一条墙钟时间轴上拆解：

$$
T_{\text{step}} = T_{\text{prefill}} + T_{\text{decode}} + T_{\text{ref\_fwd}} + T_{\text{train}} + T_{\text{sync}}
$$

设每优化步包含 $`P_{\text{batch}}`$ 道题目，每题提示长度 $`L_p`$、平均生成长度 $`L_r`$、组采样数 $`G`$（SFT 取 1，DPO 取 2，PPO 取 1，GRPO 默认取 8），则本步总轨迹数为 $`N_{\text{seq}} = P_{\text{batch}} \cdot G`$，总序列长度 $`T = L_p + L_r`$。

1. **Rollout Prefill 耗时 $`T_{\text{prefill}}`$**：同一题目的 $`G`$ 条采样共享提示前缀，借助 Prefix Caching 只需对提示词做一次前向计算（每词元浮点运算 $`2 N_{\text{active}}`$）：
   $$
   T_{\text{prefill}} = \frac{P_{\text{batch}} L_p \cdot 2 N_{\text{active}}}{W \cdot P_{\text{bf16}} \cdot \eta_{\text{prefill}}}
   $$
2. **Rollout Decode 耗时 $`T_{\text{decode}}`$**：这是在线 RL 真正的吞吐黑洞。每卡待生成序列数为 $`N_{\text{seq}} / W`$，受单卡 KV 显存与并发上限 $`C_{\max}`$ 限制，需要分成 $`N_{\text{wave}} = \lceil (N_{\text{seq}}/W) / C_{\max} \rceil`$ 个波次执行。单步解码平均需从 HBM 读取一份激活权重（$`2 N_{\text{active}}`$ 字节）和当前并发序列的平均历史 KV（平均长度 $`L_p + 0.5 L_r`$），同时由于同步批处理必须等待批内最长思维链生成完毕，实际解码步数会乘以长尾拖尾系数 $`\gamma_{\text{tail}}`$（工程典型值 1.8 左右）：
   $$
   t_{\text{dec\_step}} = \max\!\left(\frac{2 N_{\text{active}} + C \cdot (L_p + 0.5 L_r) \cdot b_{\text{kv}}}{BW_{\text{hbm}} \cdot \eta_{\text{bw}}},\; \frac{C \cdot 2 N_{\text{active}}}{P_{\text{bf16}} \cdot \eta_{\text{prefill}}}\right), \quad T_{\text{decode}} = N_{\text{wave}} \cdot (\gamma_{\text{tail}} L_r) \cdot t_{\text{dec\_step}}
   $$
3. **参考模型与奖励前向评分 $`T_{\text{ref\_fwd}}`$**：对生成的全部 $`N_{\text{seq}} \cdot T`$ 词元做无梯度前向打分。SFT 为 0 次；DPO 需 1 次（Ref）；GRPO 需 2 次（Ref 与旧策略对齐校验）；PPO 需 3 次（Ref、Reward Model 与旧策略）：
   $$
   T_{\text{ref\_fwd}} = k_{\text{fwd}} \cdot \frac{N_{\text{seq}} T \cdot 2 N_{\text{active}}}{W \cdot P_{\text{bf16}} \cdot \eta_{\text{prefill}}}
   $$
4. **策略与价值网络反向训练 $`T_{\text{train}}`$**：开启激活重算时每词元消耗约 $`8 N_{\text{active}}`$ 次浮点运算（不重算为 $`6 N_{\text{active}}`$），乘以可训练副本数 $`C_{\text{train}}`$：
   $$
   T_{\text{train}} = C_{\text{train}} \cdot \frac{N_{\text{seq}} T \cdot 8 N_{\text{active}}}{W \cdot P_{\text{bf16}} \cdot \eta_{\text{train}}}
   $$
5. **权重同步耗时 $`T_{\text{sync}}`$**：每步训练完成后将全部 BF16 参数（注意按总参数 $`N_{\text{total}}`$ 计算，包含 MoE 全部专家）经机内 NVLink 或跨机 InfiniBand 广播给推理引擎：
   $$
   T_{\text{sync}} = \frac{2 N_{\text{total}}}{BW_{\text{link}} \cdot \eta_{\text{comm}}}
   $$

单步美元预算则直接由集群小时单价折算：$`\text{Cost}_{\text{step}} = (T_{\text{step}} / 3600) \cdot W \cdot \text{Price}_{\text{gpu}}`$。这一组闭合公式构成全书后续 17 章所有吞吐、显存与成本分析的母方程。

## 第 3 章 主流框架的显存与调度工程机制

理解数学公式之后，还必须看清工程框架（verl、OpenRLHF、TRL、DeepSpeed 与 PyTorch FSDP）如何通过底层机制改变公式中的常数项。如果不了解这些实现细节，纸面账本就会与线上监控产生巨大偏差。

### 3.1 共置休眠与分离集群的显存博弈

在 PPO 和 GRPO 训练中，如果把训练引擎（FSDP 或 Megatron）与推理引擎（vLLM 或 SGLang）直接同时加载在同一批 GPU 上，且互不释放显存，那么峰值公式里的 $`\max(M_{\text{act}} + M_{\text{logits}}, M_{\text{kv}})`$ 就会退化为两项直接相加，甚至还会多出一份重复的 BF16 权重副本。

以 verl 为代表的混合引擎（HybridEngine）采用**同卡共置加睡眠唤醒**（Colocated Sleep/Wake）机制：
- Rollout 阶段开始前，训练引擎将优化器状态卸载至主机 CPU 内存，释放激活显存，推理引擎通过 `wake_up()` 复用空闲 HBM 构建 PagedAttention KV 块池；
- Rollout 结束并收集完整轨迹后，推理引擎调用 `sleep(level=1)` 归还全部 KV Cache 块与临时工作区（甚至在显存吃紧时把推理权重也卸载到 CPU），训练引擎再唤醒优化器状态执行前反向更新；
- 权重同步走 CUDA IPC 共享指针或机内 NVLink AllGather，无需经磁盘中转。

与之相对，OpenRLHF 在大集群场景常采用**异构分离部署（Disaggregated Placement）**：划拨固定比例的 GPU 专职跑 vLLM Rollout 集群，其余 GPU 专职跑 Actor 与 Critic 训练集群，两者通过 NCCL 广播组同步权重。分离部署彻底解耦了双方的显存峰值，且允许推理池使用独立的 TP 切分（例如 27B 推理用 TP=2，训练用 ZeRO-3 DP=8），但当采样耗时与训练耗时不匹配时，同步等待会在两套集群上分别制造空转气泡。

### 3.2 分块交叉熵与 Liger-Kernel 消灭词表尖峰

第 2 章算出 Qwen3.8-27B 在 DPO 微批为 2 时，未分块 Logits 峰值高达 18.95 GiB。现代训练框架几乎都将**分块线性交叉熵**（Fused Chunked Cross-Entropy）设为大词表模型的默认必选项（例如 Liger-Kernel 的 `LigerFusedLinearCrossEntropyLoss` 或 PyTorch `cut_cross_entropy`）。

其核心原理十分简洁：传统实现先把隐藏状态 `[B*T, H]` 与 LM-Head 权重 `[H, V]` 完整相乘，在 HBM 中物化出巨大的 `[B*T, V]` FP32 Logits 矩阵，再算 LogSumExp 与负对数似然损失。分块实现将序列维度 `B*T` 沿时间轴切分为长度 256 或 512 的小块（`chunk_size`），逐块计算线性投影、在线累加标量损失并立即在片上或小缓冲内求得该块对隐藏状态和 LM-Head 的梯度，随后立刻覆写该块缓冲。由于任何时刻 HBM 中最多只驻留一个分块的 Logits 张量，当序列长 2560 按 8 块切分时，Logits 峰值直接从 18.95 GiB 骤降至 2.37 GiB，几乎零算力损失就救回了整个 8 卡节点。

### 3.3 ZeRO-2 与 ZeRO-3 通信权衡及冻结模型分片

在 8 卡以内节点选配分片级别时，工程团队常常在 ZeRO-2 与 ZeRO-3 之间犹豫。由第 2 章公式可知，当 $`W = 8`$ 时，ZeRO-2 单卡静态占用为 $`2 + 14 / 8 = 3.75`$ 字节每参数，而 ZeRO-3 为 $`16 / 8 = 2.0`$ 字节每参数，静态显存可再省 46.7%。不过这种显存红利存在明确的通信对价：ZeRO-2 在每个优化步中只需要执行一次梯度 Reduce-Scatter 和一次参数 All-Gather（总通信量约 $`2\Psi`$）；而 ZeRO-3 为了在每层前向与反向实时拼接分片权重，必须额外多执行一次前向 All-Gather 与反向 All-Gather（总通信量升至 $`3\Psi`$，且在开启梯度累积时若不打开权重缓存，每个微批都会重复拉取权重）。因此在 Qwen3-8B 这类 8 卡 ZeRO-2 就能轻松装下的中小模型上，优先选 ZeRO-2 反而能多拿 5% 至 8% 的有效吞吐；只有面对 27B 及以上稠密模型、MoE 模型或多角色 PPO，才必须切入 ZeRO-3 或 FSDP `FULL_SHARD`。

在 ZeRO-3 与 FSDP `FULL_SHARD` 下，可训练模型自然被均分到 $`W`$ 张卡上；但工程实践中极易踩坑的一点是**忘记对冻结的 Reference 和 Reward Model 启用分片**。如果把 Qwen3.8-27B 的 Reference 模型以裸 PyTorch `nn.Module` 放在每张卡上（`shard_frozen=False`），每卡会白白多占 50.29 GiB BF16 权重，8 卡 H100 直接爆掉。正确做法是用 FSDP 或 DeepSpeed `zero.Init()` 同样包裹冻结模型，或更进一步：在离线 DPO 中提前单遍预计算所有样本的 `ref_logp` 标量落盘（第 4 章详解），在在线 RL 中将 Reference 模型按层流水从 CPU 内存流式预取，只在 `RefFwd` 阶段短暂拉入显存。

对于 70B 级模型跑在线 RL 的团队，还有一条容易忽视的 PCIe 带宽红线：将优化器状态卸载至主机内存时，Llama-3-70B 的完整 FP32 优化器状态高达 789.0 GiB（单卡在 8 卡节点上为 98.63 GiB，折合十进制 105.90 GB）。按单卡 PCIe 5.0 有效单向带宽 45 GB/s 计算，每次 Rollout 前后往返卸载加恢复一次优化器状态需要 $`2 \times 98.63 \times 1.07374 / 45 = 4.71`$ 秒。在单步总时长 500 秒以上的长思维链 GRPO 中，这 4.71 秒占比不到 1%，收益远大于成本；但在单步仅 15 秒的短回复 SFT 里，这笔卸载开销会把端到端吞吐硬生生砍掉近四分之一（约 23.9%）。因此是否启用 CPU 卸载，同样要放进时间账里算比值，而不是凭习惯一刀切。

### 3.4 MoE 架构在权重同步与专家路由上的特殊开销

观察共享基线中的 Qwen3.5-35B-A3B 与 DeepSeek-V3-671B，MoE 模型在后训练里打破了稠密模型的许多经验直觉。第一，静态显存与权重同步必须按总参数 $`N_{\text{total}}`$ 记账，256 个专家即便每词元只激活 8 个，反向更新后仍可能有任意专家被更新，因此全量 BF16 权重同步流量按 35B 或 671B 算；第二，训练阶段反向传播需要为每个路由到的 Token 保存专家派发与聚合（All-to-All）的路由索引和局部激活，通信开销对负载均衡极度敏感；第三，Rollout 解码阶段每步只读激活参数（3B 对应 6 GB，远小于 27B 稠密模型的 54 GB），使得 MoE 在在线采样环节享有天然的带宽红利，把原本卡在 Decode 的时间墙大幅推后。

## 第 4 章 CPU 模拟器实算与多模型全景账本

理论公式必须接受具体数字的检验。运行本章配套模拟器 [`../01-posttrain-ledger/sim_ledger.py`](../01-posttrain-ledger/sim_ledger.py)，可以一次性生成四套核心场景的定量账本。

```bash
python3 ../01-posttrain-ledger/sim_ledger.py --scenario all
```

### 4.1 场景一：8 卡 H100 上四范式单卡显存对账

首先对比 Qwen3-8B 与 Qwen3.8-27B 在 8×H100 SXM 80G、ZeRO-3、序列总长 2560（$`L_p=512, L_r=2048`$）、微批 2、开启梯度检查点、关闭分块 Logits 下的单卡峰值显存输出：

```text
=== Scenario 1: Per-GPU Memory Ledger (Qwen3-8B on 8x H100 SXM 80G, ZeRO-3, L=2560) ===
Paradigm Train(GiB)  Froz(GiB)  Act(GiB) Logit(GiB)  KV(GiB)  Total(GiB)    Margin Status
-----------------------------------------------------------------------------------------
SFT           15.26       0.00      2.07       5.80     0.00       26.62    +53.38     OK
DPO           15.26       1.91      4.14      11.59     0.00       36.39    +43.61     OK
GRPO          15.26       1.91      2.07       5.80     5.62       28.53    +51.47     OK
PPO           30.51       3.81      2.07       5.80     0.70       45.69    +34.31     OK

=== Scenario 1: Per-GPU Memory Ledger (Qwen3.8-27B on 8x H100 SXM 80G, ZeRO-3, L=2560) ===
Paradigm Train(GiB)  Froz(GiB)  Act(GiB) Logit(GiB)  KV(GiB)  Total(GiB)    Margin Status
-----------------------------------------------------------------------------------------
SFT           50.29       0.00      3.96       9.47     0.00       67.22    +12.78     OK
DPO           50.29       6.29      7.91      18.95     0.00       86.93     -6.93    OOM
GRPO          50.29       6.29      3.96       9.47    10.00       73.51     +6.49     OK
PPO          100.58      12.57      3.96       9.47     1.25      130.08    -50.08    OOM
```

这组数字揭示了两个容易被直觉误判的工程事实。第一，在 8 卡 H100 上跑 Qwen3.8-27B，GRPO 峰值 73.51 GiB 尚有 6.49 GiB 余量，看起来比 GRPO 更简单的离线 DPO 却以 86.93 GiB 反而爆了显存。根源正在于 DPO 将 Chosen 与 Rejected 拼入同一微批，使未分块的 248k 大词表 Logits 峰值翻倍至 18.95 GiB，激活也翻倍至 7.91 GiB。第二，PPO 单卡静态状态本身（100.58 + 12.57 = 113.15 GiB）就已经超过 80 GiB 物理红线 33 GiB 以上，无论怎么压缩激活或缩小微批都无济于事，必须将集群扩至 16 卡 H100，或切到单卡 141 GiB 的 8 卡 H200 节点，或者把 Critic 权重卸载至主机内存。

![8 卡 H100 跑 27B：DPO 因词表峰值爆显存，PPO 超上限 50 GiB](assets/01-posttrain-ledger/fig-02.svg)

### 4.2 场景二：单步墙钟时间拆解与 GRPO 组大小扫描

接着看同一套 8 卡 H100 集群运行 Qwen3.8-27B（每步 64 题、提示 512 词元、平均回复 2048 词元、长尾系数 1.8、单卡单波并发上限 16 条）的四范式耗时与费用对账：

```text
=== Scenario 2: Single-Step Wall-Clock & Cost (Qwen3.8-27B on 8x H100 SXM 80G, prompts=64, P=512, R=2048) ===
Paradigm   G Prefill(s)  Decode(s)  RefFwd(s)  Train(s)  Sync(s)  Total(s)   Roll%   $/step
-------------------------------------------------------------------------------------------
SFT        1       0.00       0.00       0.00     10.65     0.00     10.65    0.0% $ 0.0663
DPO        2       0.00       0.00       4.07     21.30     0.00     25.37    0.0% $ 0.1578
GRPO       8       0.41     409.30      32.53     85.20     0.16    527.60   77.7% $ 3.2828
PPO        1       0.41      96.87       6.10     21.30     0.16    124.84   77.9% $ 0.7768

--- GRPO Group-Size Sweep (Qwen3.8-27B on 8x H100 SXM 80G) ---
   G  Decode(s)  RefFwd(s)  Train(s)  Total(s)   Roll%   Tok/step   $/step
--------------------------------------------------------------------------
   1      96.87       4.07     10.65    112.16   86.7%     163840 $ 0.6979
   2     102.33       8.13     21.30    132.32   77.6%     327680 $ 0.8234
   4     204.65      16.27     42.60    264.08   77.6%     655360 $ 1.6432
   8     409.30      32.53     85.20    527.60   77.7%    1310720 $ 3.2828
  16     818.61      65.06    170.40   1054.63   77.7%    2621440 $ 6.5621
  32    1637.22     130.12    340.79   2108.70   77.7%    5242880 $13.1208
```

![在线 RL 单步耗时近八成卡在生成：GRPO 采样耗时 409 秒](assets/01-posttrain-ledger/fig-03.svg)

细读这两张表能得出极具指导意义的优化次序。在 GRPO（$`G=8`$）的 527.60 秒步时中，反向训练只占 85.20 秒（16.1%），参考与旧策略前向占 32.53 秒（6.2%），机内 NVLink 权重同步仅 0.16 秒（不到 0.05%），而 Decode 采样独占 409.30 秒（77.6%）。此时哪怕花费数周把反向训练的 MFU 从 42% 魔改提升到 60%，总步时也只能从 527.60 秒降到 502.0 秒，端到端提速不足 5%。相反，如果把 Rollout 权重压成 FP8（单步读权重减半）或启用异步流水采样消除长尾拖尾系数，单步就能直接砍掉两百秒以上。

再看 GRPO 组大小扫描曲线的拐点行为：当 $`G`$ 从 1 翻倍到 2 时，每卡序列数从 8 涨到 16，仍落在单波并发上限（16）以内，权重只多读一遍的额外 KV 搬运极小，因此 Decode 时间只从 96.87 秒微增至 102.33 秒（仅涨 5.6%），产出轨迹量却翻了一倍！而从 $`G=2`$ 起每卡单波已经满载，继续增大 $`G`$ 至 4、8、16、32 会使推理波次成倍增加，单步总耗时呈严格线性攀升至 2108.70 秒，单步开销涨至 $13.1208，同时 Rollout 占比稳稳锁定在 77.7%。

![GRPO 组大小 G 从 2 增至 32：步时翻 16 倍且采样稳占 78%](assets/01-posttrain-ledger/fig-05.svg)

### 4.3 场景三：五款代表模型的显存与算力背离全景

运行 `--scenario models` 横向核对全书 5 个代表模型在序列长 2048、微批 2 下的核心指标：

```text
=== Scenario 3: 5 Reference Models Post-Training Baselines (T=2048, B=2) ===
Model               TotalB   ActB  KV(KiB/t)  SFT16B(G)  PPO36B(G)  Logit(GiB)  8N(GF/t)
----------------------------------------------------------------------------------------
Qwen3-8B              8.19   8.19      144.0      122.0      274.6        4.64      65.5
Qwen3.8-27B          27.00  27.00      256.0      402.3      905.2        7.58     216.0
Qwen3.5-35B-A3B      35.00   3.00       80.0      521.5     1173.5        7.58      24.0
Llama-3-70B          70.60  70.60      320.0     1052.0     2367.0        3.91     564.8
DeepSeek-V3-671B    671.00  37.00       68.6     9998.7    22497.0        3.95     296.0
```

表格清晰地刻画出 MoE 与稠密架构的两条平行轨迹：
- **显存看总参**：Qwen3.5-35B-A3B 的 SFT 静态状态（521.5 GiB）与 PPO 静态状态（1,173.5 GiB）比 Qwen3.8-27B 高出近 30%，DeepSeek-V3-671B 的未分片 PPO 静态状态更是高达 22,497 GiB，单靠 80G 显卡光装静态状态就需要至少 282 张卡的纯 HBM 容量。
- **算力与 KV 看激活参及注意力压缩比**：Qwen3.5-35B-A3B 每词元重算训练浮点运算仅 24.0 GFLOP，且得益于仅 2 个 KV 头的设计，其 BF16 KV 仅 80.0 KiB 每词元，不到 Qwen3.8-27B（256.0 KiB）的三分之一、Llama-3-70B（320.0 KiB）的四分之一；DeepSeek-V3-671B 凭借 MLA（每层 576 维潜向量，61 层合计 70,272 B/tok），将 BF16 KV 进一步压至 68.6 KiB 每词元，为五款模型最低。这意味着一旦跨过静态显存装机门槛，MoE 配合 GQA 或 MLA 在大并发长思维链 GRPO 采样中拥有数倍的吞吐优势。
- **词表独立制造峰值**：Llama-3-70B 总参高达 70.6B，但词表仅 128,256，其未分块 Logits 峰值只有 3.91 GiB；而 27B 与 35B-A3B 的 248,320 词表在同等配置下却需要 7.58 GiB，接近 70B 模型的两倍。

### 4.4 场景四：跨四款 GPU 的集群定容与 500 步预算对比

运行 `--scenario cluster --model qwen3.8-27b`（开启 ZeRO-3 与分块 Logits，序列长 2048），比较四款 GPU 跑完 500 步（相当于 32,000 道题目的完整强化学习微调）的最低起步卡数、单步耗时与美元预算：

```text
=== Scenario 4: Cluster Sizing & 500-Step Budget (Qwen3.8-27B, ZeRO-3 + Chunked Logits, L=2048) ===
GPU                Paradigm  MinGPU   Step(s)   Roll%  500-Step($)
------------------------------------------------------------------
RTX PRO 6000 96G   SFT            8     16.85    0.0% $      26.21
RTX PRO 6000 96G   DPO            8     40.14    0.0% $      62.44
RTX PRO 6000 96G   GRPO           8    571.61   67.2% $     889.17
RTX PRO 6000 96G   PPO           16    113.36   78.3% $     352.68
H100 SXM 80G       SFT            8      8.52    0.0% $      26.51
H100 SXM 80G       DPO            8     20.29    0.0% $      63.13
H100 SXM 80G       GRPO           8    299.81   68.5% $     932.73
H100 SXM 80G       PPO           16     59.88   79.3% $     372.58
H200 SXM 141G      SFT            4     17.04    0.0% $      34.08
H200 SXM 141G      DPO            4     40.59    0.0% $      81.17
H200 SXM 141G      GRPO           4    475.81   60.4% $     951.62
H200 SXM 141G      PPO            8     56.70   61.1% $     226.79
B200 SXM 180G      SFT            4      7.49    0.0% $      21.64
B200 SXM 180G      DPO            4     17.84    0.0% $      51.54
B200 SXM 180G      GRPO           4    254.99   67.5% $     736.63
B200 SXM 180G      PPO            8     30.35   68.0% $     175.38
```

这张跨卡选型表打破了“单小时便宜就一定总预算省钱”的常见误区。RTX PRO 6000 96G 小时单价只有 H100 的一半（$1.40 对比 $2.80），在 SFT 与 DPO 场景下确实以 $26.21 和 $62.44 略胜 H100，代价是墙钟时间翻倍；而在 GRPO 与 PPO 场景中，B200 180G 凭借 180 GiB 大显存把起步卡数减半（GRPO 仅需 4 卡，PPO 仅需 8 卡），叠加 8.00 TB/s HBM 带宽大幅压缩 Decode 耗时，最终 GRPO 500 步预算仅 $736.63、PPO 仅 $175.38，在墙钟速度与总成本两个维度同时领跑。

![四类后训练范式取舍：无 Critic 的 GRPO 用采样算力换显存](assets/01-posttrain-ledger/fig-04.svg)

## 第 5 章 关键参数调优准则与故障排查

把账本投入真实集群运行，最常碰到的故障几乎全部对应于账本里某一项被低估的系数。下面给出生产高频参数的配置红线与故障排查表。

### 5.1 核心配置与定容准则

1. **先定最小卡数，再留 15% 显存安全垫**：计算 $`M_{\text{peak}}`$ 时必须按该任务最长序列（P99 而非平均长度）核算激活与 KV Cache，单卡目标占用控制在 HBM 上限的 85% 以内，防止 PyTorch CUDA 显存分配器因变长序列碎片化触发额外缓存回收甚至 OOM。
2. **大词表模型无条件启用分块交叉熵**：只要词表大小超过 100k（Qwen、Gemma、DeepSeek 系列均在此列），在 DPO、SFT 与 RL 训练脚本中必须默认启用 `LigerFusedLinearCrossEntropyLoss` 或同级分块实现，直接把 Logits 峰值锁定在 2 GiB 以内。
3. **GRPO 组大小 $`G`$ 与单卡并发上限联动**：优先把单卡每波有效并发推满至 KV 允许上限，避免出现半空波次。在 8 卡集群每步 64 题、单卡并发 16 时，$`G=2`$ 刚好填满 1 波，$`G=4, 8`$ 填满 2 波与 4 波，而选 $`G=5`$ 会因为多出 1 条溢出序列白白触发一整波同步等待，白白损失近三成吞吐。
4. **明确区分共置与分离的规模拐点**：8 卡至 32 卡中小规模节点优先用同卡共置加睡眠卸载，省去跨节点权重同步和配比调优；超过 64 卡或使用 70B 以上模型与 MoE 模型时，再转入分离部署，并按本步实测的 `Roll%`（约 70% 至 80%）切分推理卡与训练卡比例。

### 5.2 高频异常与排障对照表

| 线上现象 | 账本定位根因 | 量化判据 | 修复手段 |
|---|---|---|---|
| 27B DPO 首步前向正常，算 Loss 时瞬间 OOM | 大词表未分块 FP32 Logits 峰值叠加双倍微批 | `logits_peak_gib > 15 GiB` | 开启 Liger-Kernel 分块交叉熵，或缩小 `micro_batch` 并增大梯度累积 |
| 8 卡 PPO 刚加载完模型还未跑前向即 OOM | 四角色总静态占用超物理 HBM，或冻结 Ref 未分片 | `static_gib > 0.85 * hbm_gib` | 启用 ZeRO-3 且确认 Ref 与 RM 同样被分片；否则改用 GRPO 或扩卡至 16 卡 |
| GRPO 训练卡 `nvidia-smi` 利用率长期在 20% 徘徊 | Rollout 批内少数极长回复触发长尾同步阻塞 | 批内最大回复长度超过均值的 2.5 倍 | 设硬上限 `max_response_len`、开启异步流水 Rollout 或推理端切 FP8 KV 与权重 |
| MoE 模型训练反向极快，但每步结束卡顿十余秒 | 权重同步按总参数量走跨机低速网卡或未走 IPC | `weight_sync_s / total_s > 10%` | 机内走 CUDA IPC 共享显存，跨机改走 RoCE 或 IB RDMA 分桶异步广播 |
| 显存曲线随迭代步数缓慢锯齿攀升直至第 40 步 OOM | 变长 Rollout 轨迹造成 PyTorch 缓存分配器碎片化 | `reserved_mem - allocated_mem > 12 GiB` | 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，阶段切换后做 `empty_cache()` |
| 实测步时是账本估算的 2 倍以上，且训练段偏慢 | 激活重算未关导致隐式 CPU 卸载，或小微批打包率低 | 训练段 MFU 低于 20% | 开启梯度检查点避免显存外溢，并启用第 2 章所述序列打包与变长掩码 |

## 第 6 章 上线前核对清单、代码练习与自测

### 6.1 上线前核对清单

| 检查项 | 验收标准 |
|---|---|
| 角色静态账 | 已核对可训练与冻结副本数，确认单卡静态状态不超过物理 HBM 的 65% |
| 冻结模型分片 | 已确认 Reference 与 Reward 模型处于 ZeRO-3 或 FSDP 分片状态，无单卡重复常驻 |
| 词表峰值防护 | 词表超过 100k 的模型已启用分块交叉熵，且单卡 Logits 尖峰低于 3 GiB |
| Rollout 阶段切换 | 共置模式下已验证采样前卸载优化器、训练前释放推理 KV 池，两阶段峰值不叠加 |
| 波次与长尾控制 | 已按 P99 响应长度核算 Rollout KV，并设置硬性截断长度与合理 $`G`$ 值避免半空波次 |
| 预算与卡型签核 | 已运行 `sim_ledger.py --scenario cluster` 输出总步数预算并与团队目标口径对齐 |

### 6.2 代码练习

在 [`../01-posttrain-ledger/`](../01-posttrain-ledger/) 目录下依次运行单元测试与四类仿真场景，复现本章全部数据表，并尝试替换 `--model qwen3.5-35b-a3b` 或 `--gpu b200-180g` 观察 MoE 模型与新一代 GPU 的账本变化：

```bash
cd ../01-posttrain-ledger
python3 -m unittest test_ledger.py -v
python3 sim_ledger.py --scenario all
python3 sim_ledger.py --scenario memory --model qwen3.5-35b-a3b --gpu h100-80g --gpus 8 --zero 3
python3 sim_ledger.py --scenario step_time --model qwen3.5-35b-a3b --gpu h100-80g --gpus 8 --group-size 8
python3 sim_ledger.py --scenario cluster --model llama3-70b --gpu h200-141g
```

### 6.3 自测题

**1. 为什么在 8 卡 H100 上跑 Qwen3.8-27B 时，离线 DPO 会比在线 GRPO 先触发 OOM？**

- 在 ZeRO-3 分片下，DPO 与 GRPO 的单卡静态显存完全相同（可训练 50.29 GiB 加冻结 6.29 GiB，共 56.58 GiB）。
- 差距出在动态峰值：DPO 必须把 Chosen 与 Rejected 拼成双倍微批同时前反向，使 248,320 超大词表在未分块 FP32 Cross-Entropy 下产生 18.95 GiB Logits 尖峰与 7.91 GiB 激活，推高总显存至 86.93 GiB；而 GRPO 采样阶段 KV 峰值仅 10.00 GiB、训练阶段单倍微批 Logits 为 9.47 GiB，两阶段错峰后总计 73.51 GiB 仍可装下。开启分块交叉熵即可根治 DPO 的词表峰值问题。

**2. 为什么在 GRPO 训练中优化反向传播 kernel 的端到端收益往往低于优化推理采样引擎？**

- 由 `sim_ledger.py --scenario step_time` 可知，8 卡 H100 上 Qwen3.8-27B 跑 $`G=8`$ 的 GRPO 时，Decode 采样耗费 409.30 秒（占总步时 527.60 秒的 77.6%），而反向训练仅占 85.20 秒（16.1%）。依据阿姆达尔定律，就算把反向训练耗时压缩至零，总步时也只能减少 16.1%；反之，通过 FP8 权重推理、提升单波并发或采用异步长尾调度缩短 Decode 时间，才能直接撬动占近八成的主路径。

**3. 对比 Qwen3.5-35B-A3B 与 Qwen3.8-27B，在设计 8 卡后训练方案时各自的首要约束分别是什么？**

- Qwen3.5-35B-A3B 总参数 35B 更大，静态显存（SFT 521.5 GiB、PPO 1,173.5 GiB）与权重同步字节数都高于 27B，装机时必须先守住总参数分片与机内通信带宽红线；但一旦装下，其 3B 激活参数和 80 KiB 每词元 KV 使其计算与解码速度比 27B 快近一个数量级。
- Qwen3.8-27B 属于全激活稠密模型，每词元训练需 216.0 GFLOP、单步解码需搬运 54 GB 权重，在 8 卡集群上最先撞上的是 Decode 显存带宽墙与长思维链的算力预算墙。

### 6.4 下一步

本章确立了全书通用的后训练显存与算力记账坐标系，但默认每条训练序列都紧密填满且每个词元都参与有效梯度计算。真实指令微调语料的长度服从极度偏斜的重尾分布，直接按最大长度补齐会白白浪费超过七成的有效算力，而粗暴拼接又会造成跨样本注意力污染与梯度权重偏移。下一章 [RL-02｜基础｜SFT 数据打包与损失掩码：序列拼接、Padding 浪费与 FlashAttention 变长掩码](./02-sft-packing-mask.md) 将深入数据流水线底层，拆解装箱算法、变长因果掩码与词元级损失归一化的精确账本。

## 参考文献

[1] Ouyang et al. Training language models to follow instructions with human feedback (InstructGPT). NeurIPS 2022. <https://arxiv.org/abs/2203.02155>

[2] Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. <https://arxiv.org/abs/2305.18290>

[3] Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). 2024. <https://arxiv.org/abs/2402.03300>

[4] Rajbhandari et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC 2020. <https://arxiv.org/abs/1910.02054>

[5] Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models. MLSys 2023. <https://arxiv.org/abs/2205.05198>

[6] Sheng et al. HybridFlow: A Flexible and Efficient RLHF Framework (verl). EuroSys 2025. <https://arxiv.org/abs/2409.19256>

[7] Hu et al. OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework. 2024. <https://arxiv.org/abs/2405.11143>

[8] Hsu et al. Liger Kernel: Efficient Triton Kernels for LLM Training. 2024. <https://arxiv.org/abs/2410.10989>

---

[在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/01-posttrain-ledger.ipynb) · 下一章：[RL-02｜基础｜SFT 数据打包与损失掩码：序列拼接、Padding 浪费与 FlashAttention 变长掩码](./02-sft-packing-mask.md) · [目录](./README.md)
