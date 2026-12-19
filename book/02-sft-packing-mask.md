# RL-02｜基础｜SFT 数据打包与损失掩码：序列拼接、Padding 浪费与 FlashAttention 变长掩码

> **一句话主张**：重尾指令语料若按最大长度补齐会白白浪费超过八成算力，而粗暴拼接又会造成跨样本注意力泄漏、位置编码漂移与梯度权重失衡，必须用装箱算法、变长前缀索引与全局词元损失归一化三件工程手段联合化解。
>
> **阅读地图**：第 1 章剖析指令微调语料的重尾分布特征与 Padding 吞吐黑洞；第 2 章推导序列装箱效率、二次方注意力膨胀与梯度累积偏差的精确数学公式；第 3 章拆解 FlashAttention 变长接口、RoPE 位置重置、多轮对话标签掩码及跨卡词元同步的框架实现；第 4 章用 CPU 模拟器实算四类批组织策略、三类装箱算法、32k 窗口掩码开销与梯度权重偏移的定量数据；第 5 章给出生产调参与常见微调失效排查对照表；第 6 章提供上线核对清单、配套练习与自测题。
>
> **代码与 Colab**：配套目录 [`../02-sft-packing-mask/`](../02-sft-packing-mask/) 包含纯 Python 标准库模拟器 [`sim_packing.py`](../02-sft-packing-mask/sim_packing.py)、11 个单元测试 [`test_packing.py`](../02-sft-packing-mask/test_packing.py) 与使用说明 [`README.md`](../02-sft-packing-mask/README.md)。点击 [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/02-sft-packing-mask.ipynb) 可直接在 CPU 运行时复现本章全部实验结果。

## 导读：五条量化结论

1. **重尾指令语料下静态补齐的算力浪费高达 85.95%**。在 4,000 条涵盖短问答、代码与长文档的合成 SFT 语料（均值 1151.3 词元、中位数 683、P99 达 6818、最大窗口 8192）上，Static Max-Pad 的有效词元占比仅 14.05%，二次注意力运算量暴涨至理想值的 22.95 倍；即便是 Dynamic Batch-Pad（批大小 16），有效词元率也仅升至 25.90%，浪费仍高达 74.10%。
2. **降序最佳适应装箱可将 8k 窗口填充率推至 99.85%，吞吐加速 7.10 倍**。相比顺序贪心拼接在 4k、8k、16k 窗口下 80.38% 至 91.19% 的填充率，BFD（Best-Fit Decreasing）在三档窗口均把填充率稳稳压在 99.77% 以上，在 8k 窗口下将 4,000 条样本压入 563 个满箱（仅 36 个训练批），把 776,975 词元的尾部浪费压降至 6,927 词元。
3. **二维掩码随窗口长度平方爆炸，而变长前缀索引几乎零显存且砍掉八倍注意力算力**。在 Qwen3-8B 开启全层重算、微批为 2、子序列均长 1024 时，将打包窗口扩到 32k 会让 BF16 二维掩码独自吃掉 4,096 MiB（整整 4.0 GiB）显存，因果注意力算力飙升至 2,533.27 TFLOP；改用 FlashAttention `flash_attn_varlen_func` 后，元数据仅占 0.25 MiB，注意力浮点运算量下降 32 倍至 79.16 TFLOP，单步墙钟耗时缩短 35.9%。
4. **遗漏多轮对话末尾结束符或误把 Pad 与 EOS 复用是 SFT 推理复读的首要元凶**。PyTorch 交叉熵通过 `ignore_index=-100` 跳过非监督词元；System 与各轮 User 提示词必须置 `-100`，但每轮 Assistant 结尾的 `<|im_end|>` 必须保留真实词元编号参与损失计算，且严禁将 Pad 位置保留为有效标签。
5. **梯度累积中对各微批损失直接取算术平均，会让短回复词元的梯度权重被放大数倍**。在四微批累积步（有效监督词元分别为 128、512、1024、2048）中，传统微批平均法使最短微批每个词元的梯度权重高达全局词元归一化的 7.25 倍，而最长微批只有 0.45 倍，两端相差整整 16 倍，并导致日志上报的 Step Loss 高估 24.44%。

## 第 1 章 指令语料的重尾困境与打包代价

预训练语料可以通过滑动窗口把数十亿词元的文档无缝切成固定长度（例如 4096 或 8192）的规整矩形张量，有效词元利用率天然接近 100%。然而，进入指令微调（SFT）与思维链冷启动阶段后，每条样本都是一段独立的对话或推理任务，长度跨度从几十词元的简单问答一直延伸到上万词元的代码仓库改写与长文档摘要。

在数据工程上，这种高度右偏的长度分布（中位数只有几百词元，P99 却逼近上下文窗口上限）立刻制造了一个两难困局。若像图像分类一样直接把张量补齐到矩形，GPU 绝大多数时间都在对 `<pad>` 占位符做无意义的矩阵乘；若为了消除补齐而把多条样本首尾相接塞进同一条定长序列，又会引发三类极其隐蔽的语义与数值错误：**跨样本注意力串台**、**位置编码错位**以及**损失权重偏移**。

### 1.1 四类批组织策略的演进脉络

面对变长指令样本，训练流水线通常经历四个演进阶段：

- **静态最大长度补齐（Static Max-Pad）**：所有样本统一右补齐至模型最大上下文 $`L_{\max}`$（如 8192）。代码最简单，张量形状恒定，方便静态图编译，但对中位数仅数百词元的指令集来说算力浪费极大。
- **动态批内补齐（Dynamic Batch-Pad）**：在 `DataCollator` 阶段只补齐到当前微批内最长样本的长度 $`\max_{i \in \mathcal{B}} L_i`$。表面上看省去了全局最大值，但只要微批大小达到 8 或 16，根据极值统计规律，每个批几乎必然混入至少一条长尾样本，拖着整批短样本一起做补齐计算。
- **长度排序分桶（Sorted Bucketing）**：先按长度给样本排序，再把长度相近的样本编进同一个微批。这虽然把批内补齐降到 2% 以内，却带来了两项致命副作用：其一，训练顺序失去随机性，模型在连续数百步内只见短问答、随后连续数百步只见长文档，造成剧烈的梯度分布漂移与遗忘；其二，分布式数据并行（DDP、ZeRO 或 FSDP）中不同卡抽到不同长度的桶，短序列卡必须空转等待长序列卡完成反向传播，形成严重的跨卡木桶气泡。
- **序列装箱打包加变长掩码（Packing + Varlen Attention）**：将随机打乱后的多条样本按装箱算法紧凑拼接成接近满载的固定长度 $`L_{\text{pack}}`$（如 8192），同时通过前缀和索引隔离样本边界。这样既保持了各卡计算量严格均衡、彻底消灭跨卡气泡，又维持了每步样本的随机混合分布。

![静态补齐浪费 86% 词元，BFD 打包把有效占比拉到 99.85%](assets/02-sft-packing-mask/fig-01.svg)

### 1.2 粗暴拼接带来的三类隐蔽污染

早期开源微调脚本为了图省事，常把所有对话文本用 `<|endoftext|>` 串成一长条再按 `pack_len` 硬切，完全沿用预训练的标准因果掩码。这种做法在 SFT 上会埋下三颗暗雷：

1. **跨样本上下文泄漏**：第 2 条样本在计算自注意力时，能够直接看见第 1 条样本的问题和答案。当两条样本主题无关时，注意力分布被无意义历史键向量稀释；当数据集存在相近题目时，模型甚至会学会偷看前文答案，导致验证集泛化能力暴跌。
2. **RoPE 相对位置偏移**：旋转位置编码依赖每个词元从 0 开始的局部位置索引。如果不重置位置编号，排在 8k 打包序列末尾的第 6 条短问答会被赋予 7200 至 7600 的位置编码，而真实推理时短问答的位置始终位于 0 至 400，训练与推理的位置分布彻底错位。
3. **跨界截断与标签错位**：按固定字节硬切会把一条样本拦腰截断到两个箱里，前半段缺失结束符 `<|im_end|>`，后半段缺失系统提示与提问背景，模型被迫在残缺上下文上强行拟合答案。

解决这些问题绝不需要牺牲吞吐，只需在数据组装和注意力核函数之间建立标准化的变长接口协议。

## 第 2 章 装箱效率、注意力膨胀与损失偏差的数学推导

为了精确评估每项数据流水线优化的收益，下面给出三个核心物理量的定量方程。

### 2.1 有效词元占比与注意力二次方膨胀

设数据集包含 $`N`$ 条样本，第 $`i`$ 条样本长度为 $`L_i \le L_{\max}`$，总有效词元数为 $`T_{\text{valid}} = \sum_{i=1}^N L_i`$。对于任意一种组织方案，若构造出 $`M`$ 个微批，第 $`b`$ 个微批包含 $`B_b`$ 条序列且补齐后的统一长度为 $`L_b`$，则实际喂入 GPU 的总词元槽位数为 $`T_{\text{padded}} = \sum_{b=1}^M B_b L_b`$，有效词元占比 $`\rho_{\text{valid}}`$ 为：

$$
\rho_{\text{valid}} = \frac{T_{\text{valid}}}{T_{\text{padded}}} = \frac{\sum_{i=1}^N L_i}{\sum_{b=1}^M B_b L_b}
$$

线性层（QKV 投影、Output 投影与 SwiGLU MLP）的浮点运算量与词元槽位数呈线性正比，因此静态补齐相比打包方案在线性层上的算力膨胀倍率为 $`T_{\text{static}} / T_{\text{pack}}`$。而自注意力层的前反向计算量与序列长度的平方成正比，在标准因果注意力下，每个 Transformer 层无重算的前向加反向总浮点运算约为 $`6 H_q d_h T^2`$（考虑因果下三角减半后，前向 $`2 H_q d_h T^2`$ 加反向 $`4 H_q d_h T^2`$，即 3 倍前向）；当与线性层一致开启全层激活重算（线性层 $`8 N_{\text{active}}`$，4 倍前向）时，反向阶段需额外重算一次前向注意力，每层因果注意力总浮点运算相应升至 $`8 H_q d_h T^2`$（前向 $`2`$、重算 $`2`$、反向 $`4`$，共 4 倍前向）。无论是否开启重算，理想无冗余的逐样本因果注意力总运算量均正比于 $`\sum_{i=1}^N L_i^2`$，而补齐方案下的实际注意力膨胀倍率 $`\kappa_{\text{attn}}`$ 为：

$$
\kappa_{\text{attn}} = \frac{\sum_{b=1}^M B_b L_b^2}{\sum_{i=1}^N L_i^2}
$$

在动态批补齐下，由于长度呈重尾分布，批内最大长度的期望 $`\mathbb{E}[\max_{1 \le j \le B} L_j]`$ 随微批大小 $`B`$ 迅速向分布上分位数靠拢。哪怕只有一条 6k 长度的样本掉进 16 条样本的微批里，其余 15 条 500 词元样本的注意力计算量就会各自膨胀 $`(6000 / 500)^2 = 144`$ 倍！

### 2.2 装箱算法与无污染变长注意力算力比

将 $`N`$ 条样本装入容量为 $`L_{\text{pack}}`$ 的箱中，使箱数 $`K`$ 最小，是经典的一维装箱问题（1D Bin Packing）。SFT 数据预处理常用三类启发式算法：

- **顺序贪心（Sequential Greedy）**：保持样本流顺序，能塞进当前箱就追加，塞不下就关闭当前箱并新开一箱。时间复杂度 $`O(N)`$，支持流式在线读取，但当前箱剩余 1500 槽位而下一条样本恰好长 2000 时，这 1500 槽位就被永久浪费。
- **降序首次适应（First-Fit Decreasing, FFD）**：将一批缓冲样本（如 4,000 条或整份分片）按长度从大到小排序，依次放进第一个剩余空间足够的箱子。优先安置难塞的长样本，再用大量短样本把缝隙填满，理论最坏箱数不超过最优解的 $`11/9\;\text{OPT} + 6/9`$。
- **降序最佳适应（Best-Fit Decreasing, BFD）**：同样按长度降序排列，每次用二分查找将当前样本塞进剩余空间最小但仍能容纳它的箱子（紧致贴合）。借助维护有序空闲表，时间复杂度仅 $`O(N \log K)`$，在百万条指令语料上用单核 CPU 几秒即可跑完，填满后按箱粒度整体打乱（Bin-level Shuffling），即可完美恢复训练步间的随机性。

装箱完成后，假设单个长度为 $`L_{\text{pack}}`$ 的箱里紧凑拼入了 $`m`$ 条子序列，每条均长 $`L_{\text{sub}} = L_{\text{pack}} / m`$。若强行用标准二维掩码 `[B, 1, L_pack, L_pack]` 计算注意力，无论掩码矩阵上把跨样本区域填成多少个 $`-\infty`$，朴素 SDPA 矩阵乘依然要对整张 $`L_{\text{pack}} \times L_{\text{pack}}`$ 分数矩阵执行乘加，其注意力算力与真正跳过零块的变长核函数之比为：

$$
\frac{\text{FLOPs}_{\text{2D-mask}}}{\text{FLOPs}_{\text{varlen}}} = \frac{L_{\text{pack}}^2}{\sum_{j=1}^m L_j^2} = \frac{(m L_{\text{sub}})^2}{m L_{\text{sub}}^2} = m
$$

同时，BF16 二维掩码本身的显存占用为 $`M_{\text{mask}} = 2 B L_{\text{pack}}^2`$ 字节，随打包长度平方增长；而变长前缀索引 `cu_seqlens`（每箱仅需 $`m + 1`$ 个 32 位整数）与重置后的 `position_ids`（$`L_{\text{pack}}`$ 个 32 位整数）总显存仅 $`4 B (L_{\text{pack}} + m + 1)`$ 字节，两者相差数千倍。

### 2.3 梯度累积下的词元级损失归一化偏差

打包与损失掩码结合之后，还会暴露一个极易被忽视的数学陷阱。假设一个全局优化步由 $`G_a`$ 个梯度累积微批（或 $`G_a`$ 张数据并行卡）组成，第 $`k`$ 个微批虽然打包总长度同为 $`L_{\text{pack}}`$，但内部包含的**有效监督词元数** $`n_k`$（即 `labels != -100` 的 Assistant 词元数）却可能天差地别——例如微批 0 里多是长提示加短回答（$`n_0 = 128`$），微批 3 里多是短题目加长思维链（$`n_3 = 2048`$）。

常规 PyTorch 训练循环在每个微批内直接调用默认 `CrossEntropyLoss(reduction="mean")`，再除以累积步数 $`G_a`$ 后做反向累加：

$$
\mathcal{L}_{\text{naive}} = \frac{1}{G_a} \sum_{k=1}^{G_a} \left( \frac{1}{n_k} \sum_{t \in \mathcal{V}_k} \ell_{k,t} \right) = \sum_{k=1}^{G_a} \sum_{t \in \mathcal{V}_k} \underbrace{\frac{1}{G_a \cdot n_k}}_{w_{\text{naive}}(k)} \ell_{k,t}
$$

而在真正等价于大批量训练的**全局词元平均**（Global Token-Level Mean）下，全局总有效词元数 $`N_{\text{valid}} = \sum_{k=1}^{G_a} n_k`$，每个监督词元理应拥有完全相等的梯度权重 $`w_{\text{global}} = 1 / N_{\text{valid}}`$：

$$
\mathcal{L}_{\text{global}} = \frac{1}{\sum_{k=1}^{G_a} n_k} \sum_{k=1}^{G_a} \sum_{t \in \mathcal{V}_k} \ell_{k,t}
$$

对比两者的逐词元权重比值：

$$
\frac{w_{\text{naive}}(k)}{w_{\text{global}}} = \frac{\bar{n}}{n_k}, \qquad \bar{n} = \frac{1}{G_a} \sum_{j=1}^{G_a} n_j
$$

只要各微批的有效监督词元数不均，朴素微批均值法就会系统性地把短回复微批的每词元梯度放大 $`\bar{n} / n_k`$ 倍，同时把长思维链微批的梯度压扁。在跨卡 DDP 训练中，这种失衡同样存在：各卡各自对本地 `mean()` 梯度做 All-Reduce 求平均，本质上也是对卡内有效词元数取倒数加权。

## 第 3 章 框架底层实现：变长核函数、RoPE 重置与多轮掩码

理解数学账之后，我们把视角下沉到 PyTorch、FlashAttention、Transformers 与 verl 的底层实现，看清无污染打包流水线的每一步数据结构是如何流转的。

![无污染打包流水线：四步将碎片样本压成满载变长张量](assets/02-sft-packing-mask/fig-02.svg)

### 3.1 `flash_attn_varlen_func` 与 `cu_seqlens` 协议

传统注意力输入形状为四维张量 `[B, T, H, D]`，要求每条序列等长。FlashAttention-2 与 FlashAttention-3 提供的变长接口 `flash_attn_varlen_qkvpacked_func` 与 `flash_attn_varlen_func` 将整个微批的所有有效词元直接去补齐后展平为三维张量 `[total_tokens, H, D]`，并接收三个轻量级整数参数：

- `cu_seqlens_q` 与 `cu_seqlens_k`：类型为 `torch.int32` 的一维累积长度前缀和数组，长度为 `num_seqs + 1`。例如一个箱内拼入长度分别为 3、2、4 的三条子序列，则 `cu_seqlens = [0, 3, 5, 9]`；
- `max_seqlen_q` 与 `max_seqlen_k`：当前展平批次中最长单条子序列的长度标量（上例中为 4），用于在 CUDA Grid 启动阶段确定沿序列维度切分 Tile Block 的上限；
- `causal=True`：在每个独立子序列区间 `[cu_seqlens[i], cu_seqlens[i+1])` 内部自动执行下三角因果掩码，CUDA 线程块一旦发现当前 Query 块与 Key 块跨越子序列边界或位于主对角线右上侧，直接跳过整个块的计算与片上访存，既不分配任何二维掩码显存，也绝不做跨界点积。

在 PyTorch 2.5 及以上版本中，FlexAttention 也能通过 `create_block_mask` 配合 `document_id[q_idx] == document_id[kv_idx]` 生成稀疏块掩码达到相近的跳过计算效果；而 Hugging Face Transformers 已在 `attn_implementation="flash_attention_2"` 路径中原生打通了这一逻辑——只要 DataCollator 传入重置后的 `position_ids`（检测到索引下降即自动切分边界并推导 `cu_seqlens`），无需手改模型前向代码就能无感走入变长分支。

### 3.2 RoPE 位置索引重置与 Shift-By-One 边界隔离

在把三条长度分别为 3、2、4 的样本拼成一条长度为 9 的展平序列时，除了构造 `cu_seqlens = [0, 3, 5, 9]`，还必须同步检查两处边界细节：

1. **逐子序列重置 `position_ids`**：上例的位置编号必须是 `[0, 1, 2, 0, 1, 0, 1, 2, 3]`，而非连续递增的 `[0, 1, ..., 8]`。当旋转位置编码施加到 `Q` 与 `K` 时，每条样本都从第 0 号旋转角起步，保证与单样本推理时的位置编码分布完全一致。
2. **Next-Token Prediction 移位边界防串台**：自回归语言模型的交叉熵在计算损失时，是用位置 $`t`$ 的隐藏状态预测位置 $`t + 1`$ 的标签，通常写作 `shift_logits = logits[:-1]` 与 `shift_labels = labels[1:]`。如果样本 1 的最后一个词元是 `<|im_end|>`（位于索引 2），而样本 2 的第一个词元是 `<|im_start|>`（位于索引 3），若未加保护，位置 2 的输出就会被强迫去预测样本 2 的开头词元！标准做法有两条：要么在拼接阶段确保每条样本的首个词元（必然属于 System 或 User 提示词前缀）在 `labels` 中严格置为 `-100`，从而 `shift_labels[2] == labels[3] == -100` 自然屏蔽跨界梯度；要么在打包器显式把每个样本边界之后的第一个移位目标强制覆写为 `-100`。

### 3.3 多轮对话标签掩码与 EOS 陷阱

多轮对话通常遵循 ChatML 或模型专属的对话模板（如 `<|im_start|>role\ncontent<|im_end|>\n`）。构造监督标签时必须逐段扫描特殊边界词元，严格区分计算损失与忽略损失的区间。

![多轮对话标签掩码四条红线：漏留 EOS 与错位截断最致命](assets/02-sft-packing-mask/fig-05.svg)

工程实践中排查出最高频的三类标签掩码事故如下：
- **误把 `<|im_end|>` 掩码成 `-100`**：写正则或切分模板时只把 Assistant 正文标为有效标签，忘了把紧跟正文的结束符 `<|im_end|>` 纳入损失。结果模型在训练期间从未学过何时停止说话，推理上线后每条回答都一路生成到 `max_new_tokens` 才强行截断。
- **Pad Token 复用 EOS Token 却忘记在 `labels` 中改写 `-100`**：Llama 等早期词表没有独立 `<pad>` 词元，许多教程顺手设置 `tokenizer.pad_token = tokenizer.eos_token`。如果在做补齐时只生成了 `attention_mask = 0` 却把 `labels` 直接复制自 `input_ids`，尾部成百上千个 Pad 位置全都会被当成真实 EOS 监督信号参与梯度更新，训练几十步后模型就会在输出三两个词后瞬间吐出结束符。
- **BPE 分词边界粘连导致掩码偏移**：直接对拼好的整段对话字符串分词，再按子串匹配寻找 Assistant 开头位置，经常因为前后换行符与空格被 BPE 合并成单个词元导致起止下标偏移一两位。可靠做法是按消息列表逐轮调用分词器，分别生成每段对应的 `input_ids` 与 `labels` 列表后再逐段拼接，从根源消除偏移。

### 3.4 正确实现全局词元损失归一化

消除第 2.3 节推导出的 16 倍梯度权重偏差，只需在训练循环中改动三行代码（已被 Hugging Face Transformers 4.46+ 与 verl 采纳为默认修复）：

1. 在损失函数处使用 `reduction="sum"`（而非 `"mean"`），算出当前微批所有有效词元的交叉熵总和 `loss_sum` 与本地有效词元计数 `local_valid_tokens = (shift_labels != -100).sum()`；
2. 跨梯度累积步（以及跨数据并行卡执行一次轻量级标量 `all_reduce(SUM)`）汇总整个全局批次的总有效词元数 `global_valid_tokens`；
3. 如果需要逐微批提前调用 `backward()` 节省激活显存，则提前在 DataLoader 预扫当前全局步内全部微批的 `global_valid_tokens`（仅需对整数张量求和，耗时微秒级），每个微批直接执行 `(loss_sum / global_valid_tokens * world_size).backward()`（乘以 `world_size` 是为了抵消 DDP 内部对梯度桶的自动平均）。这样无论各微批包含多少条短问答或长思维链，全局每个有效监督词元对参数更新的贡献都严格相等。

### 3.5 多卡负载均衡与上下文并行下的打包边界

在 8 卡至 64 卡分布式训练集群中，即使每张卡拿到的打包序列总长度都等于 8192，卡与卡之间的计算耗时仍可能存在差异。原因在于注意力层的平方项成本取决于**箱内子序列的长度平方和** $`\sum_j L_j^2`$，而不仅仅是长度和 $`\sum_j L_j`$。假设 0 号卡抽到 1 条 8192 词元的单样本箱，其平方和为 $`6.71 \times 10^7`$；1 号卡抽到 8 条 1024 词元的拼箱，平方和只有 $`8.39 \times 10^6`$，两者注意力算力相差 8 倍。在 32k 乃至 64k 长上下文微调里，这种卡间算力方差会直接演化成步尾的 All-Reduce 等待气泡。

工业级训练框架（如 verl 与 Megatron-LM 的负载均衡调度器）采用**双指标贪心分发**（Load-Balanced Dispatch）解决这一问题：在每个全局步内，先按每箱的综合计算代价 $`c_b = \alpha \sum L_j + \beta \sum L_j^2`$ 降序排序，再采用 Karmarkar-Karp 或最小负载优先规则分配给各数据并行 rank，使所有卡在单个微批内的注意力与 MLP 总耗时方差压缩至 3% 以内。当单条样本长度超过单卡显存极限（例如 64k 或 128k 长文档）而必须启用上下文并行（Ulysses 或 Ring Attention）时，还需确保每个子序列在切分前补齐至上下文并行度 $`p_{\text{cp}}`$ 的整数倍，并把 `cu_seqlens` 按切分块边界同步映射，才能在不破坏因果掩码的前提下发挥多卡并发优势。

## 第 4 章 CPU 模拟器实算与多维度对比账本

运行本章配套模拟器 [`../02-sft-packing-mask/sim_packing.py`](../02-sft-packing-mask/sim_packing.py)，获取四套完整场景的实算数据。

```bash
python3 ../02-sft-packing-mask/sim_packing.py --scenario all
```

### 4.1 场景一：4,000 条重尾语料上四类批组织策略对比

模拟器按固定随机种子（`seed=42`）构造了包含 65% 短中对话、25% 多轮与代码、10% 长上下文文档的 4,000 条样本集，长度分布为均值 1151.3、P50 = 683、P90 = 2589、P99 = 6818、最大值 8192。微批大小设为 16 时输出如下：

```text
=== Scenario 1: Padding Waste on Heavy-Tailed SFT Corpus (N=4000, max_len=8192, BS=16) ===
Length distribution: mean=1151.3, P50=683, P90=2589, P99=6818, max=8192
Strategy              Batches   Valid%   Waste%    AttnX  Speedup
-----------------------------------------------------------------
Static Max-Pad            250   14.05%   85.95%   22.95x    1.00x
Dynamic Batch-Pad         250   25.90%   74.10%    7.98x    1.84x
Sorted Bucketing          250   98.68%    1.32%    1.04x    7.02x
BFD Pack + Varlen          36   99.85%    0.15%    1.00x    7.10x
```

数字给出了极其直观的工程排序：Static Max-Pad 把 85.95% 的 GPU 算力喂给了补齐占位符，注意力开销是理想值的 22.95 倍；很多人以为加上 Dynamic Batch-Pad 就已经够好了，实算却揭穿它的有效词元率仅有 25.90%，接近四分之三的算力仍在空转，且注意力运算依然膨胀近 8 倍。Sorted Bucketing 虽然把有效占比拉到 98.68%，但批次数仍停留在 250 且破坏了随机性；唯有 BFD Pack 搭配 FlashAttention Varlen 在保持完全随机性的前提下，把 250 批压缩到 36 批、有效占比达 99.85%、注意力膨胀归零（1.00 倍）、相对静态补齐提速 7.10 倍。

### 4.2 场景二：三种装箱算法在 4k、8k、16k 窗口下的效率对照

继续对比顺序贪心、FFD 与 BFD 在三档主流打包窗口下的装箱紧致度：

```text
=== Scenario 2: Packing Algorithms Across Window Sizes (N=4000, seed=42) ===
 Window Algorithm            Bins    Fill%   WasteTok  vs Static
----------------------------------------------------------------
   4096 Seq Greedy           1317   80.38%    1058529      3.04x
   4096 FFD                  1061   99.77%       9953      3.77x
   4096 BFD                  1061   99.77%       9953      3.77x
   8192 Seq Greedy            657   85.56%     776975      6.09x
   8192 FFD                   563   99.85%       6927      7.10x
   8192 BFD                   563   99.85%       6927      7.10x
  16384 Seq Greedy            311   91.19%     448989     12.86x
  16384 FFD                   284   99.86%       6621     14.08x
  16384 BFD                   284   99.86%       6621     14.08x
```

观察三点规律：第一，在 4k 窗口下，单条样本长度与窗口之比偏大，顺序贪心的尾箱碎片率高达 19.62%（白白浪费 1,058,529 词元）；换用 FFD 或 BFD 后，箱数从 1317 骤降至 1061，填充率跃升至 99.77%，仅浪费 9,953 词元，直接多挤出近 24% 的免费吞吐。第二，随着打包窗口扩到 8k 和 16k，BFD 的填充率稳定在 99.85% 与 99.86%，相对静态补齐分别提速 7.10 倍和 14.08 倍。第三，由于指令语料中大量短问答充当了理想的“填缝沙砾”，FFD 与 BFD 在此类真实重尾分布上几乎贴近理论下界，工程上采用 $`O(N \log K)`$ 的二分 BFD 实现既快又稳。

### 4.3 场景三：二维掩码显存平方爆炸与变长注意力步时对照

在 Qwen3-8B @ H100 SXM 80G（微批 2、每条子序列长 1024）下，将打包窗口从 4k 扫描至 32k，定量核算二维掩码与 FlashAttention Varlen 的显存及步时差异：

```text
=== Scenario 3: Mask Memory & Attention FLOPs (Qwen3-8B on H100 SXM 80G, B=2, subseq=1024) ===
PackLen Mode                      Mask(MiB)   Attn(GF)    MLP(GF)  Total(GF)  Step(ms)
--------------------------------------------------------------------------------------
   4096 Naive 2D Causal (Leaky)       64.00    39582.4   536739.8   576322.3   1387.46
   4096 2D Block-Diag (SDPA)          64.00    39582.4   536739.8   576322.3   1387.46
   4096 FlashAttn Varlen               0.03     9895.6   536739.8   546635.4   1315.99
   8192 Naive 2D Causal (Leaky)      256.00   158329.7  1073479.7  1231809.4   2965.50
   8192 2D Block-Diag (SDPA)         256.00   158329.7  1073479.7  1231809.4   2965.50
   8192 FlashAttn Varlen               0.06    19791.2  1073479.7  1093270.9   2631.98
  16384 Naive 2D Causal (Leaky)     1024.00   633318.7  2146959.4  2780278.1   6693.34
  16384 2D Block-Diag (SDPA)        1024.00   633318.7  2146959.4  2780278.1   6693.34
  16384 FlashAttn Varlen               0.13    39582.4  2146959.4  2186541.8   5263.96
  32768 Naive 2D Causal (Leaky)     4096.00  2533274.8  4293918.7  6827193.5  16436.02
  32768 2D Block-Diag (SDPA)        4096.00  2533274.8  4293918.7  6827193.5  16436.02
  32768 FlashAttn Varlen               0.25    79164.8  4293918.7  4373083.6  10527.91
```

![三类掩码实现对照：FlashAttn Varlen 同时消掉显存与算力浪费](assets/02-sft-packing-mask/fig-03.svg)

这组扫描数据清晰展示了长度拉大后的相变过程：在 4k 窗口时，注意力只占总浮点运算量的 6.9%，2D 掩码只占 64 MiB，两者的单步耗时差距仅 5.2%；但打包窗口一扩到 16k 和 32k，平方项瞬间接管战场——32k 窗口下 2D 掩码单张张量就飙升至 4,096 MiB（4.0 GiB），且注意力算力从 79.16 TFLOP 暴涨 32 倍至 2,533.27 TFLOP，占到整步计算量的 37.1%，使单步耗时从 10,527.91 ms 恶化至 16,436.02 ms。只要开启 FlashAttn Varlen，无论窗口扩到 16k 还是 32k，每千词元单价时间都保持严格线性恒定（32k 的 10,527.91 ms 正好是 8k 的 2,631.98 ms 的 4.00 倍）。

![打包窗口扩到 32K 时：2D 掩码显存暴涨至 4 GiB 且注意力涨 32 倍](assets/02-sft-packing-mask/fig-04.svg)

### 4.4 场景四：梯度累积损失归一化偏差量化

最后运行 `--scenario loss_bias`，检查梯度累积步数 `GA=4`、各微批有效监督词元数分别为 128、512、1024、2048 时的权重失衡：

```text
=== Scenario 4: Gradient Accumulation Loss Normalization Bias (GA=4) ===
 MB  ValidTok   MeanCE   NaiveW/tok  GlobalW/tok  BiasRatio
-----------------------------------------------------------
  0       128     2.40     0.001953     0.000269      7.25x
  1       512     1.85     0.000488     0.000269      1.81x
  2      1024     1.50     0.000244     0.000269      0.91x
  3      2048     1.15     0.000122     0.000269      0.45x
Reported step loss: naive=1.7250 vs exact_global=1.3862 (overestimate +24.44%)
```

![微批均值累积让短样本词元权重放大 7.25 倍，两端相差 16 倍](assets/02-sft-packing-mask/fig-06.svg)

短回复微批（MB-0，仅 128 有效监督词元）里的每个词元获得了全局均衡值 7.25 倍的梯度权重，而长思维链微批（MB-3，2048 有效词元）里的每个词元只分到 0.45 倍权重，两者相差整整 16 倍！在真实的混合指令微调任务里，这种偏差会迫使模型过度迎合简短机械的问答模板，同时在长推理、多步代码生成任务上欠拟合；并且连日志曲线都会被系统性扭曲——同一批数据上报的朴素损失是 1.7250，比真实词元平均损失 1.3862 凭空高出 24.44%。

## 第 5 章 生产调参指南与常见微调故障排查

### 5.1 打包窗口与数据流水线配置准则

1. **打包窗口选型与硬件显存平衡**：通常将 `pack_len` 设为语料 P99 长度向上取 2 的幂次（如 8192 或 16384），超长样本（超过 `pack_len` 的极少数文档）优先切分或单独路由到长上下文阶段，不要为了 0.5% 的 64k 样本强行把全局窗口拉大导致激活与 Logits 峰值爆表。
2. **离线预装箱加按箱打乱**：对于超过十万条的静态 SFT 数据集，建议在训练前用 BFD 一次性离线装箱并写入 Parquet 或 Arrow 分片（附带 `cu_seqlens` 与有效监督词元数 `valid_tokens` 元数据），每个 Epoch 内对箱顺序做随机打乱（Bin Shuffle）。如果需要跨 Epoch 改变样本配对组合，可按 Epoch 种子做带微扰动长度的 BFD 重装箱。
3. **打包样本数量与有效 Batch Size 对齐**：切换到 Packing 后，单个微批承载的样本数从 1 条骤增至 6 至 10 条，而总有效词元数暴涨 7 倍！如果不按**全局每步总词元数**（Tokens per Step）重新折算 `gradient_accumulation_steps` 与学习率，实际优化步数会突然缩水 7 倍，导致模型欠训练。正确口诀是：先固定全局每步词元预算（例如每步 128k 或 256k 有效词元），再反推 `GA = target_tokens / (world_size * micro_batch * pack_len)`。

### 5.2 常见故障现象与排障对照表

| 线上故障现象 | 根因定位 | 快速验证手段 | 修复方案 |
|---|---|---|---|
| 开启 Packing 后验证集损失上升，回答出现无关话题串味 | 仍走普通 2D 因果掩码，或未向 FlashAttention 传递 `cu_seqlens` | 构造两条极短样本拼成 1 箱，单步检查第 2 条输出对第 1 条输入的梯度是否为零 | 升级并启用 `flash_attention_2` 变长路径，校验 `position_ids` 在样本边界归零 |
| 模型回答极其流畅但永远不停止，直到撞上 `max_new_tokens` | 多轮标签构造时误把 `<|im_end|>` 置为 `-100` | 打印任意样本中 `labels != -100` 对应的解码文本，检查末尾是否含结束符 | 修正多轮掩码切分脚本，确保每轮 Assistant 结尾 EOS 均保留真实编号 |
| 训练 50 步后模型只输出几个字就立刻结束回复 | `pad_token` 复用了 `eos_token` 且未将尾部 Pad 标签覆写为 `-100` | 统计每个微批 `labels == eos_token_id` 的数量是否远大于样本数 | 显式将所有 Pad 位置的 `labels` 设为 `-100`，或为词表指定专用 Pad 编号 |
| SFT 切换 Packing 后训练速度变快，但长推理任务评测掉点明显 | 梯度累积仍用 `mean-of-means`，且未按总词元重新折算步数与学习率 | 打印同一累积步内各微批 `valid_tokens` 最大值与最小值之比 | 改用全局词元归一化（`sum / global_valid_tokens`），并按总词元重算累积步数 |
| 16k 或 32k 窗口下跑打包训练突然 OOM，但静态显存远未满 | 模型回退到了 `eager` 或 `sdpa` 并物化了 `[B, 1, L, L]` 浮点掩码 | 用 `torch.cuda.memory_summary()` 查看是否出现单块 1 至 4 GiB 临时分配 | 强制锁定 `attn_implementation="flash_attention_2"` 并校验输入张量无冗余 4D mask |
| 多轮对话中模型时不时自己冒充用户继续往下提问 | 标签掩码只遮盖了第一轮 User，漏遮第 2 轮及之后的 User 片段 | 逐轮打印 `(token_str, label_id)` 对照表，核查第 2 轮提问是否为 `-100` | 改用逐消息遍历状态机生成标签，所有非 `assistant` 角色一律填 `-100` |

## 第 6 章 上线前核对清单、代码练习与自测

### 6.1 上线前核对清单

| 检查项 | 验收标准 |
|---|---|
| 填充率验证 | 离线或在线装箱后，训练集平均填充率高于 95%（BFD 下应达 99% 以上） |
| 边界梯度隔离单测 | 对拼入同箱的两条样本做前反向单测，样本 2 的损失对样本 1 输入嵌入的梯度严格为 0 |
| RoPE 位置重置 | 检查打包后的 `position_ids`，每条子序列起点严格重置为 0 |
| 多轮标签抽检 | 随机抽检 20 条多轮样本：所有 System、User 与 Pad 均为 `-100`，每轮 Assistant 结尾 `<|im_end|>` 均非 `-100` |
| 全局词元归一化 | 开启梯度累积与多卡 DDP 时，所有有效监督词元的梯度权重偏差为 1.00x，无短回复放大效应 |
| 全局词元预算对齐 | 开启 Packing 后已按固定 Tokens per Step 重算 `gradient_accumulation_steps`，保证总优化步数不变 |

### 6.2 代码练习

在 [`../02-sft-packing-mask/`](../02-sft-packing-mask/) 下运行全部单元测试与四套场景，并尝试调整 `--pack-len 16384` 与 `--model qwen3.8-27b` 观察不同模型在长窗口下的注意力算力占比变化：

```bash
cd ../02-sft-packing-mask
python3 -m unittest test_packing.py -v
python3 sim_packing.py --scenario all
python3 sim_packing.py --scenario padding --pack-len 16384 --batch-size 16
python3 sim_packing.py --scenario attn_cost --model qwen3.8-27b --gpu h100-80g
python3 sim_packing.py --scenario loss_bias
```

### 6.3 自测题

**1. 为什么在重尾 SFT 语料上，Dynamic Batch-Pad 的有效词元占比依然只有 25.90%？**

- 动态批内补齐仍要求同一微批内的全部 16 条样本对齐到批内最长样本的长度。在重尾分布（均值 1151、P90 达 2589、P99 达 6818）中，从语料随机抽 16 条样本时，至少抽中 1 条长度超过 2589 词元样本的概率高达 $`1 - 0.9^{16} = 81.5\%`$。单条长尾样本就会把其余 15 条短样本全部拉长补齐，导致 74.10% 的词元槽位白白浪费。

**2. 同样是阻止跨样本注意力污染，2D 分块对角掩码与 FlashAttention Varlen 在 32k 窗口下的本质区别是什么？**

- 2D 分块对角掩码虽然在数值上通过加 $`-\infty`$ 屏蔽了跨界权重，但在工程上必须先在 HBM 中物化 `[B, 1, 32768, 32768]` 的巨型张量（微批 2 下高达 4,096 MiB），且常规矩阵乘核仍对全部零块执行了乘加运算，全层重算下注意力浮点运算量随窗口平方膨胀 32 倍（2,533.27 TFLOP）。
- FlashAttention Varlen 仅传 0.25 MiB 的 `cu_seqlens` 前缀和与重置后的 `position_ids`，在 CUDA 块调度层直接跳过非对角子序列块，彻底消除二维掩码显存并把注意力运算压回 79.16 TFLOP，单步总耗时节省 35.9%。

**3. 为什么在梯度累积里把 4 个微批的 `loss.mean()` 直接除以 4 累加，会让短回复样本主导梯度方向？**

- 因为各微批的 `mean()` 各自除以了本微批的有效监督词元数 $`n_k`$。当微批 0 只有 128 个有效监督词元、微批 3 有 2048 个有效词元时，微批 0 里每个词元分到的梯度系数为 $`1 / (4 \times 128)`$，微批 3 里每个词元只分到 $`1 / (4 \times 2048)`$，短样本单词元权重是长样本的整整 16 倍。改用 `reduction="sum"` 并除以整个全局累积步的总有效词元数 $`\sum n_k`$ 即可使所有有效词元严格等权。

### 6.4 下一步

本章通过 BFD 装箱、变长掩码与全局词元归一化把 SFT 数据流水线的算力利用率榨到了 99.85%。但对于显存预算有限的单卡或小集群团队而言，全量微调 27B 乃至 70B 模型光静态参数和优化器状态就动辄数百至上千 GiB，根本跨不过装机门槛。下一章 [RL-03｜基础｜LoRA 与 QLoRA 显存账本：秩选择、NF4 反量化开销与梯度检查点取舍](./03-lora-qlora-ledger.md) 将展开参数高效微调的完整账本，算清低秩旁路、4-bit 双重量化反量化带宽与激活重算之间的精确取舍。

## 参考文献

[1] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. ICLR 2024. <https://arxiv.org/abs/2307.08691>

[2] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. NeurIPS 2024. <https://arxiv.org/abs/2407.08608>

[3] Krell et al. Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance. 2021. <https://arxiv.org/abs/2107.02027>

[4] Su et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. Neurocomputing 2024. <https://arxiv.org/abs/2104.09864>

[5] He et al. FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention. PyTorch Blog 2024. <https://pytorch.org/blog/flexattention/>

[6] Hugging Face. Fixing Gradient Accumulation Bug across Transformers & TRL (Token-Level Loss Normalization). 2024. <https://huggingface.co/blog/gradient_accumulation>

---

[在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/02-sft-packing-mask.ipynb) · 上一章：[RL-01｜基础｜后训练账本：SFT、DPO、PPO 与 GRPO 的显存和算力全景](./01-posttrain-ledger.md) · 下一章：[RL-03｜基础｜LoRA 与 QLoRA 显存账本：秩选择、NF4 反量化开销与梯度检查点取舍](./03-lora-qlora-ledger.md) · [目录](./README.md)
