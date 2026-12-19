# RL-04｜算法｜偏好对齐与 DPO 家族：参考模型显存、长度偏置、IPO 与 SimPO 对照

> **一句话主张**：离线偏好对齐用闭式隐式奖励省去了奖励模型与在线采样，但同步引入了参考模型显存开销、求和式长度偏置、确定性过拟合与正样本似然坍塌四类结构性缺陷，必须通过算法变体（IPO、SimPO、DPO+NLL）与参考模型消除工程协同治理。
>
> **阅读地图**：第 1 章从监督微调的负反馈盲区出发，梳理离线偏好对齐的问题域；第 2 章严谨推导从 Bradley-Terry 偏好模型与 KL 约束 RL 到 DPO 闭式解的数学变换，并剖析梯度推动力、似然坍塌、长度偏置以及 IPO、SimPO、DPO+NLL 的目标函数差异；第 3 章拆解参考模型预计算、LoRA 禁用适配器共享基座、拼接前向与 TRL 及 OpenRLHF 的实现细节；第 4 章用 CPU 模拟器实算动力学轨迹、长度翻转曲线、四类参考模型显存与成本账及噪声鲁棒性对比；第 5 章给出超参调优区间与常见对齐崩坏排障表；第 6 章提供上线核对清单、配套练习与自测题。
>
> **代码与 Colab**：配套目录 [`../04-dpo-preference/`](../04-dpo-preference/) 包含纯 Python 标准库模拟器 [`sim_dpo.py`](../04-dpo-preference/sim_dpo.py)、10 个单元测试 [`test_dpo.py`](../04-dpo-preference/test_dpo.py) 与使用说明 [`README.md`](../04-dpo-preference/README.md)。点击 [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/04-dpo-preference.ipynb) 可直接在 CPU 运行时复现本章全部实验表格。

## 导读：五条量化结论

1. **求和式对数概率存在致命长度翻转，正回复长过负回复 1.5 倍即可反转隐式奖励符号**。当优选回复每词元质量高于劣选回复（均值对数概率分别为 -1.10 与 -1.25 nat/tok、劣选长 256 词元）时，等长下求和差为 +38.40 nat；一旦优选回复拉长至 384 词元（1.5 倍），求和差瞬间反转为 -102.40 nat，4.0 倍长度时更跌至 -806.40 nat；而 SimPO 长度归一化均值差在任意长度比下严格恒定为 +0.150 nat/tok。
2. **标准 DPO 的梯度推动力永不归零，而 IPO 在超过靶心后主动反向回拉**。在 $`\tau = 0.1`$ 时，IPO 设定有限目标靶心 $`h^* = 1 / (2\tau) = 5.0`$，当隐式差值 $`h`$ 涨到 8.0 与 10.0 时推动力分别转为 -6.0 与 -10.0，强制把策略拉回参考分布附近；零噪声偏好数据迭代 160 步后，DPO 的 KL 代理漂移至 6.85、SimPO 漂移至 10.88，而 IPO 稳稳收敛在 1.00。
3. **高特征耦合下纯对比损失会引发正负样本似然同步下跌，叠加 NLL 锚定即可根治**。在 80 步耦合梯度仿真（耦合系数 0.85）中，DPO 虽然把正负间隔拉大到 +0.370，却把优选回复的对数概率从 -1.200 拖跌至 -1.520（降幅 -0.320），SimPO 更是拖跌 -0.685；加入权重 0.25 的正样本交叉熵锚定项（DPO+NLL）后，优选对数概率稳健抬升至 -0.323（增幅 +0.877），同时保持 +0.549 的清晰间隔。
4. **未分片常驻参考模型会直接击穿 8 卡 H100 显存，预计算与 SimPO 可立省 16% 成本**。在 8×H100 80G 跑 Qwen3.8-27B（ZeRO-3，序列 1024）时，在线未分片参考模型单卡占 109.14 GiB 直接 OOM；ZeRO-3 分片参考模型降至 65.14 GiB、单步 10.15 秒（每 100k 偏好对 $98.64）；离线预计算标量对数概率（100k 对仅占 1.6 MiB 磁盘）或采用无参考的 SimPO 直接消去 6.29 GiB 显存与 1.63 秒前向耗时，单步降至 8.52 秒（每 100k 对 $82.83，省 16.0%）。
5. **LoRA 复用基座加 `disable_adapter()` 是大参数偏好微调最省显存的通用方案**。对 Llama-3-70B 跑 8×H200 141G 离线偏好微调时，即便是去掉参考模型的全量 SimPO 仍以 142.04 GiB 略微越界 OOM；采用 BF16 LoRA 并在参考前向阶段临时关闭低秩适配器，单卡显存暴降至 27.77 GiB，单步仅 20.96 秒，每 100k 偏好对成本降至 $262.02。

## 第 1 章 超越模仿学习：偏好对齐的问题域

前三章围绕监督微调（SFT）建立起了一套高效的工程体系。但 SFT 本质上仍是**纯正向模仿学习**——它只会告诉模型“对于这条提示词，去抬高这段参考答案的生成概率”，却从不显式告知模型“哪一类看似通顺的回答是幻觉、冗长废话、安全越界或代码漏洞”。在训练结束后，模型依然可能给高质量回答分配 0.35 的概率，同时给一条隐含逻辑错误的劣质回答分配 0.30 的概率，推理采样时只需一点温度扰动就会滑向错误分支。

早期强化学习对齐（RLHF-PPO）通过两阶段流程引入负反馈：先在人类或自动标注的成对偏好数据集 $`\mathcal{D} = \{(x, y_w, y_l)\}`$（其中 $`y_w`$ 为优选回复 Chosen，$`y_l`$ 为劣选回复 Rejected）上训练一个独立的神经奖励模型（Reward Model），再用 PPO 在线采样并用奖励模型打分优化策略。正如第 1 章账本所算，PPO 需要同时在集群里驻留四个完整模型副本（单参数 36 字节）并承受近八成的在线采样耗时，调参极其敏感。

直接偏好优化（Direct Preference Optimization, DPO）在 2023 年提出了一个极具优雅性的数学发现：在带有 KL 散度约束的强化学习目标下，最优策略与奖励函数之间存在精确的一一映射，因此可以直接把奖励模型从损失函数中代数消去，只用一份冻结的参考模型和一份可训练策略模型，在离线偏好对上执行类似二分类的交叉熵更新，彻底避开了奖励模型训练与在线 Rollout 采样。

然而，当工业界把 DPO 推向 27B、70B 模型以及数学推理、代码生成和长对话对齐场景后，很快撞上了四道棘手的工程与算法墙：**参考模型吃掉额外显存与两成算力**、**回复长短不一时出现严重长度偏置**、**干净高置信偏好对上策略无限漂移过拟合**，以及**优选回复概率莫名其妙跟着劣选回复一起下跌的似然坍塌**。本章将逐一拆解这四个问题及其对应变体（IPO、SimPO、DPO+NLL）的数学本质与系统账本。

## 第 2 章 从 Bradley-Terry 到 DPO 家族的数学推导

### 2.1 闭式解推导：代数消去奖励模型与配分函数

考虑带参考策略 $`\pi_{\text{ref}}`$ KL 散度正则化的经典 RLHF 目标函数：

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)} \!\left[ r(x, y) \right] - \beta \, \mathbb{D}_{\text{KL}}\!\left( \pi_\theta(y|x) \,\|\, \pi_{\text{ref}}(y|x) \right)
$$

其中 $`\beta > 0`$ 控制策略偏离初始 SFT 参考模型的惩罚刚度。对该泛函关于 $`\pi_\theta`$ 求变分极值，可以求得唯一的解析闭式最优策略：

$$
\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)
$$

配分函数 $`Z(x)`$ 需要对指数级庞大的全部可能回复空间求和，直接计算在物理上绝无可能。但把上式反解出奖励函数 $`r(x, y)`$，奇迹发生了：

$$
r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

将这一表达式代入基于成对比较的 **Bradley-Terry 偏好概率模型** $`p^*(y_w \succ y_l | x) = \sigma(r(x, y_w) - r(x, y_l))`$ 中，由于优选回复 $`y_w`$ 与劣选回复 $`y_l`$ 共享同一个提示词 $`x`$，只依赖于 $`x`$ 的难算项 $`\beta \log Z(x)`$ 在作差瞬间被**严格抵消**：

$$
p^*(y_w \succ y_l | x) = \sigma\!\left( \beta \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)
$$

用参数化策略 $`\pi_\theta`$ 替换最优策略 $`\pi^*`$，对偏好数据集做最大似然估计，即得到标准 **DPO 损失函数**。记策略相对参考模型的隐式对数似然差为 $`h_\theta(x, y_w, y_l) = \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}`$，则：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \!\left[ \log \sigma\!\left( \beta \, h_\theta(x, y_w, y_l) \right) \right]
$$

### 2.2 梯度动力学与似然坍塌（Likelihood Displacement）

对参数 $`\theta`$ 求导，DPO 梯度呈现出极具启发性的结构：

$$
\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E} \!\left[ \underbrace{\sigma\!\left( -\beta \, h_\theta \right)}_{\text{错误排序放大系数}} \left( \nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x) \right) \right]
$$

这个梯度公式包含两层机制：
1. **自适应难例加权**：当模型当前错误地把劣选回复排在优选回复前面（$`h_\theta < 0`$）时，系数 $`\sigma(-\beta h_\theta)`$ 接近 1，施加强烈修正梯度；当模型已排对顺序（$`h_\theta > 0`$）时，系数平滑衰减。
2. **似然坍塌的数学根源**：仔细观察括号里的差值项 $`\nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x)`$。DPO 损失只关心两条回复概率之**差** $`h_\theta`$ 变大，而不关心 $`\log \pi_\theta(y_w|x)`$ 本身是涨还是跌！在实际推理与代码偏好对中，$`y_w`$ 与 $`y_l`$ 往往前半段极其相似（高特征梯度余弦耦合 $`\rho \approx 0.85`$），同时由于 Softmax 交叉熵的曲率不对称性，压低一个词元概率的梯度效应常常大于抬高一个已近高概率词元的效应。于是反向更新压低 $`\log \pi_\theta(y_l|x)`$ 时，负梯度顺着共享特征把 $`\log \pi_\theta(y_w|x)`$ 一并拖垮！结果监控面板上 `rewards/margins` 和 `rewards/accuracies` 看似一路飘红飙升至 99%，而真实的 `logps/chosen` 却断崖式下跌，生成的文本开始出现词频坍塌、胡言乱语或丢失数学推导精度。

最直接的治本之策是在 DPO 损失上叠加正样本负对数似然锚定项（即 RPO 或 MPO 风格的 **DPO+NLL**）：

$$
\mathcal{L}_{\text{DPO+NLL}}(\theta) = \mathcal{L}_{\text{DPO}}(\theta) - \lambda_{\text{nll}} \, \frac{1}{|y_w|} \log \pi_\theta(y_w|x)
$$

其中权重 $`\lambda_{\text{nll}}`$ 通常取 0.1 至 0.25，用适度的正向监督力把优选回复的概率牢牢锚在合理分布上，防止负样本排斥力拖垮语言模型基本盘。

### 2.3 IPO、SimPO 与长度偏置的数学解构

除了似然坍塌，标准 DPO 还存在两处深刻缺陷，催生了 IPO 与 SimPO 两个主流变体。

**缺陷一：零噪声确定性偏好对上的无界过拟合（引出 IPO）**。在 Bradley-Terry 模型中，如果某条偏好对的真实偏好概率接近 100%（例如数学题正确解对比错误解，零噪声），DPO 的 Logistic 损失 $`-\log \sigma(\beta h)`$ 只有在 $`h \to +\infty`$ 时才取到下界 0。无论 $`\beta`$ 设得多大，它的梯度推动力 $`\beta \sigma(-\beta h)`$ 始终严格大于 0，不断把策略推离参考模型，最终导致 KL 散度无限漂移、模型丧失通用能力。

Azar 等人提出的 **IPO**（Identity Preference Optimization）跳过 Bradley-Terry 的指数变换，直接对隐式差值 $`h_\theta`$ 施加有界二次方回归损失：

$$
\mathcal{L}_{\text{IPO}}(\theta) = \mathbb{E} \!\left[ \left( h_\theta(x, y_w, y_l) - \frac{1}{2\tau} \right)^2 \right]
$$

对 $`h_\theta`$ 求负梯度推动力得到 $`-\partial \mathcal{L}_{\text{IPO}} / \partial h_\theta = 2\left(\frac{1}{2\tau} - h_\theta\right)`$。它给模型竖起了一块精确的物理靶心 $`h^* = 1/(2\tau)`$：差值未达靶心时正向推高，一旦超过靶心，梯度立即反号并主动把策略拉回来！更优美的是，当数据集存在比例为 $`p`$ 的随机标签噪声翻转时，IPO 的理论收敛不动点严格等于 $`(1 - 2p) / (2\tau)`$，天然具备抗噪声与限幅能力。

![IPO 超过靶心 5.0 反向回拉，DPO 与 SimPO 持续正向外推](assets/04-dpo-preference/fig-02.svg)

**缺陷二：求和式长度偏置与参考模型开销（引出 SimPO）**。标准 DPO 计算整条序列的对数概率时采取**词元求和**形式：$`\log \pi_\theta(y|x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t | x, y_{<t})`$。由于每个词元的对数概率严格为负数（典型均值约 -1.10 至 -1.25 nat/tok），一条长度为 512 词元的回复天然比 256 词元的回复多累加 256 个负数。在训练目标里，如果数据集中优选回复普遍偏长（或偏短），或者参考模型与当前策略在长度维度的基线无法完美抵消，求和式奖励就会产生剧烈的长度偏置——要么迫使模型疯狂堆砌车轱辘话凑长度，要么在长回复上系统性反转奖励符号。

Meng 等人提出的 **SimPO**（Simple Preference Optimization）一举解决两个痛点：第一，直接用**长度归一化的平均对数概率**作为隐式奖励，让训练目标与推理时的长度归一化束搜索完全对齐；第二，彻底去掉参考模型 $`\pi_{\text{ref}}`$，改用显式目标间隔 $`\gamma > 0`$ 替代 KL 锚定：

$$
\mathcal{L}_{\text{SimPO}}(\theta) = -\mathbb{E} \!\left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l|x) - \gamma \right) \right]
$$

SimPO 不仅从结构上消除了长度偏置，还将参考模型的静态显存和前向算力一次性清零。代价是缺少 $`\pi_{\text{ref}}`$ 的硬性 KL 牵引，因此在训练时对学习率上限（通常需压低至 $`3 \times 10^{-7}`$ 至 $`8 \times 10^{-7}`$）与迭代轮数（通常 1 个 Epoch 即止）更加敏感。

### 2.4 单阶段融合视角：ORPO 与 CPO 的定位对照

除了在标准 SFT 检查点之后追加独立偏好阶段，社区还发展出两条试图合并“监督微调加偏好对齐”的衍生路线：**CPO**（Contrastive Preference Optimization）与 **ORPO**（Odds Ratio Preference Optimization）。两者均移除了参考模型以压低显存：
- **CPO** 在数学形式上等价于去掉参考模型后的 DPO 叠加标准 NLL 正样本损失（$`\mathcal{L}_{\text{CPO}} = -\log \sigma(\beta \log \pi_\theta(y_w|x) - \beta \log \pi_\theta(y_l|x)) - \lambda \log \pi_\theta(y_w|x)`$），直接用 NLL 项同时承担冷启动拟合与防止似然坍塌双重职责。
- **ORPO** 则用生成赔率（Odds，即 $`\text{odds}_\theta(y|x) = \frac{P_\theta(y|x)}{1 - P_\theta(y|x)}`$，其中 $`P_\theta`$ 为长度归一化几何平均概率）构造赔率比惩罚项 $`-\lambda \log \sigma\!\left(\log \frac{\text{odds}_\theta(y_w|x)}{\text{odds}_\theta(y_l|x)}\right)`$ 并直接加在标准 SFT 交叉熵损失上，从而支持从预训练基座模型出发，单阶段同步完成指令遵循与偏好区分。

从系统交付视角看，单阶段 ORPO 在显存受限且仅有一套固定偏好对的小型项目里能省去一套 SFT 检查点的保存与切换开销；但对于中大型模型团队而言，两阶段解耦（先用大规模多样化 SFT 数据把能力基座打牢，再基于高质量小批量偏好对做 DPO、IPO 或 SimPO 快速迭代）依然是主流范式，因为它允许团队用同一份 SFT 检查点并行消融多种偏好配比与算法超参，而无需每次从头重训数十亿词元的 SFT 语料。

## 第 3 章 工程实现机制：参考模型消除与拼接前向

把 DPO 家族投入 27B 与 70B 集群生产时，算力与显存账本的核心围绕两项系统优化展开：如何最小化参考模型的代价，以及如何在一次前向中高效塞进正负样本对。

![DPO 每步需做参考前向，预计算与 SimPO 直接消去这条分支](assets/04-dpo-preference/fig-01.svg)

### 3.1 参考模型的四种工程处置路线

面对必须保留 $`\pi_{\text{ref}}`$ 的 DPO、IPO 与 DPO+NLL，工程框架（TRL、OpenRLHF、verl、LLaMA-Factory）提供了四种截然不同的部署策略：

1. **在线常驻未分片参考模型（反面教材）**：直接在每张卡上实例化一份完整的冻结 BF16 `ref_model`。对 Qwen3.8-27B 而言每卡凭空多吃 50.29 GiB，叠加 ZeRO-3 策略状态后达 109.14 GiB，8 卡 H100 直接爆显存。
2. **在线 ZeRO-3 或 FSDP 分片参考模型**：将冻结的参考模型同样纳入分片池，单卡静态显存除以卡数 $`W`$（27B 在 8 卡上仅占 6.29 GiB），但每步仍需执行一次完整的 `no_grad` 前向并伴随参数 All-Gather 通信。当需要在训练过程中动态在线重采样或实时修改数据增强时，这是最通用的选择。
3. **LoRA 禁用适配器共享基座（`disable_adapter()`）**：如果策略采用 BF16 LoRA 或 QLoRA 微调，在同一次优化步内先打开低秩适配器跑一遍策略前向、再调用 PEFT 的 `with model.disable_adapter():` 跑一遍参考前向。整机只需存一份基座权重，参考模型新增静态显存严格为 **0.00 GiB**，同时还能享受第 3 章算出的跳过基座 `dW` 矩阵乘的 25% 算力红利！
4. **离线预计算参考对数概率（Precompute Ref Logprobs）**：离线偏好数据集是静态固定的，且参考模型全程冻结不变，这意味着每条样本的标量 $`\log \pi_{\text{ref}}(y_w|x)`$ 与 $`\log \pi_{\text{ref}}(y_l|x)`$ 在整个训练周期中永远是两个常数！训练正式开始前，用纯推理配置（可开大微批、无需激活与优化器、全速 Prefill）单遍扫完语料，把每条样本的这两个 FP64 标量写进 Parquet 数据列——**100,000 条偏好对只需占用 1.6 MiB 磁盘空间**！随后训练期彻底卸载参考模型，零 Ref 显存、零 Ref 前向耗时，在工程开销上直接追平无参考的 SimPO。

### 3.2 拼接前向、共享前缀与变长打包

在具体前向计算中，每条偏好样本包含 `(x, y_w)` 与 `(x, y_l)` 两条序列。如果分开调用两次 `model(input_ids)`，不仅会翻倍 Kernel 启动与 ZeRO-3 参数 All-Gather 次数，还会让通信和计算切片过碎。主流框架普遍采用**拼接前向**（Concatenated Forward）：把当前微批的 $`B`$ 条优选序列与 $`B`$ 条劣选序列沿批维度拼成长度统一的双倍微批（$`2B`$），一次性前向输出全部 Logits，仅对回复区间计算移位交叉熵求和或求平均（提示词前缀与 Pad 位置按第 2 章规则严格置 `-100` 屏蔽）。

更进一步，若提示词 $`x`$ 很长（例如 4k 上下文 RAG 问答或长代码仓库背景）而回复只有 256 词元，把 `x` 分别拼在 `y_w` 和 `y_l` 前面会白白重复计算一遍漫长的提示词 Prefill！使用第 2 章介绍的 FlashAttention 变长掩码扩展（树状前缀掩码或共享 KV 缓存），可以让 `y_w` 和 `y_l` 共享同一段 `x` 的前向计算，仅在回复分叉处各自独立应用因果掩码，在长提示偏好对齐中直接砍掉接近四成的总浮点运算量。

同时注意一个高频实现细节：**DPO 的大词表 Logits 峰值优化**。因为拼接前向将微批加倍为 $`2B`$，如第 1 章实测所示，248k 大词表在未分块交叉熵下很容易触爆 80G 显存；接入 Liger-Kernel 的 `LigerFusedLinearDPOLoss`（直接按块把隐藏状态投影、算对数概率并融合 DPO、IPO、SimPO 损失）可以把整个偏好损失阶段的临时显存压缩 85% 以上。

### 3.3 偏好对变长打包与回复级归约映射

如果偏好数据集的长度同样服从重尾分布（例如短对话对长度 300 词元、长代码审阅对长度 3,500 词元），仅仅把单条样本的正负回复拼成双倍微批仍会遭遇第 2 章揭示的 Padding 算力黑洞。OpenRLHF 与 TRL 的最新打包实现将第 2 章的 FlashAttention Varlen 协议无缝延伸到了偏好训练中：

1. 将多条偏好样本的正回复与负回复全部按 `cu_seqlens` 紧凑装入同一条一维展平序列，并确保同一对样本的 `(x, y_w)` 与 `(x, y_l)` 必须落在同一张 GPU 的同一个微批箱内（成对绑定装箱，绝不把 `y_w` 与 `y_l` 拆到不同微批或不同卡上，否则无法计算成对差值）；
2. 前向输出展平词元级对数概率后，不再沿固定二维矩形求行和，而是借助每段子序列的归属编号 `seq_idx` 执行一次 GPU 侧的 `scatter_add_`（按段累加有效回复词元的对数概率并统计每段回复长度 `resp_len`）；
3. 随后按偶数索引取优选总对数概率、奇数索引取劣选总对数概率，直接送入 DPO、IPO 或 SimPO 损失公式。这套成对变长打包与分块词表融合叠加后，可在长短混合偏好语料上把端到端吞吐再拉高 3 至 4 倍，同时保持与非打包版本在浮点精度内完全等价的梯度。

## 第 4 章 CPU 模拟器实算与多维度账本对比

运行配套模拟器 [`../04-dpo-preference/sim_dpo.py`](../04-dpo-preference/sim_dpo.py)，获取四套完整场景的精确数字。

```bash
python3 ../04-dpo-preference/sim_dpo.py --scenario all
```

### 4.1 场景一：梯度推动力曲线与似然坍塌轨迹

首先看 DPO（$`\beta=0.1`$）、IPO（$`\tau=0.1`$，靶心 5.0）与 SimPO（$`\beta=2.0, \gamma=1.0`$）在隐式差值 $`h \in [-4, +10]`$ 上的损失与推动力输出，以及 80 步特征耦合仿真轨迹：

```text
=== Scenario 1A: Gradient Push Force (-dL/dh) Across Implicit Margin h ===
Margin h    DPO_L  DPO_push    IPO_L  IPO_push  SimPO_L  SimPO_push
-------------------------------------------------------------------
    -4.0   0.9130    0.0599  81.0000  +18.0000   1.9530      0.1716
    -2.0   0.7981    0.0550  49.0000  +14.0000   1.6204      0.1604
     0.0   0.6931    0.0500  25.0000  +10.0000   1.3133      0.1462
     2.0   0.5981    0.0450   9.0000   +6.0000   1.0375      0.1291
     5.0   0.4741    0.0378   0.0000   +0.0000   0.6931      0.1000
     8.0   0.3711    0.0310   9.0000   -6.0000   0.4375      0.0709
    10.0   0.3133    0.0269  25.0000  -10.0000   0.3133      0.0538

=== Scenario 1B: Likelihood Displacement Trajectory (80 steps, coupling=0.85) ===
Method       Init_w  Final_w   Delta_w   Init_l  Final_l   Margin
-----------------------------------------------------------------
DPO          -1.200   -1.520    -0.320   -1.350   -1.891   +0.370
IPO          -1.200   -1.489    -0.289   -1.350   -1.838   +0.349
SimPO        -1.200   -1.885    -0.685   -1.350   -2.506   +0.621
DPO+NLL      -1.200   -0.323    +0.877   -1.350   -0.871   +0.549
```

Scenario 1B 生动复现了生产训练日志里最让工程师困惑的“假繁荣”现象：在纯对比算法（DPO、IPO、SimPO）下，`Margin` 从初始 +0.150 漂亮地扩张到 +0.349 至 +0.621，可 `Final_w` 全线下跌（DPO 跌 -0.320，SimPO 因无 Ref 约束且推力更猛暴跌 -0.685），全靠把劣选回复踩得更深来撑大间隔！只有在引入 NLL 正样本锚定（DPO+NLL）后，优选对数概率才反转为净增长 +0.877（升至 -0.323），彻底终结似然坍塌。

### 4.2 场景二：回复长度比扫参下的符号翻转

设定优选回复每词元质量显著高于劣选回复（$`\bar{\ell}_w = -1.10 > \bar{\ell}_l = -1.25`$），固定劣选回复长度 256 词元，把优选回复长度从 128 扫至 1024：

```text
=== Scenario 2: Length Bias (avg_logp_w=-1.10 > avg_logp_l=-1.25, L_l=256, beta_dpo=0.1) ===
  L_w   L_l  Ratio  DPO_SumDiff  DPO_bMargin  SignFlip  SimPO_Avg   SimPO_M
---------------------------------------------------------------------------
  128   256   0.5x      +179.20       +17.92        ok     +0.150    -0.700
  256   256   1.0x       +38.40        +3.84        ok     +0.150    -0.700
  384   256   1.5x      -102.40       -10.24     FLIP!     +0.150    -0.700
  512   256   2.0x      -243.20       -24.32     FLIP!     +0.150    -0.700
  768   256   3.0x      -524.80       -52.48     FLIP!     +0.150    -0.700
 1024   256   4.0x      -806.40       -80.64     FLIP!     +0.150    -0.700
```

![正回复长于负回复 1.5 倍时，求和式对数概率差直接反转成负](assets/04-dpo-preference/fig-03.svg)

只需优选回复比劣选回复多写 50%（384 词元对比 256 词元），原本应该为正的质量优势在求和式对数概率下立刻翻转为 -102.40 nat！在 4 倍长度比下，求和式偏置扩大到惊人的 -806.40 nat，而 SimPO 的长度归一化均值差纹丝不动地守在 +0.150 nat/tok。在真实对齐语料里，如果人工标注员偏好详尽回答（$`L_w > L_l`$），求和式 DPO 会通过隐式奖励差异不断向长序列注入失真梯度，要么诱发极端“冗长症”（Verbosity Bias），要么在无参考锚定时反过来惩罚高质量长回复。

### 4.3 场景三：四种参考模型工程方案在 27B 与 70B 上的完整账本

比较 8 卡 H100 跑 Qwen3.8-27B 与 8 卡 H200 跑 Llama-3-70B（均开启 ZeRO-3、分块 Logits 与梯度检查点，序列长度 1024）的四类方案：

```text
=== Scenario 3: Reference Model Engineering Strategies (Qwen3.8-27B on 8x H100 SXM 80G, ZeRO-3, L=1024) ===
Strategy                  Pol(G)  Ref(G)  Dyn(G)  Tot(G)  Fit  Ref(s)  Trn(s)  Tot(s)   $/100k
----------------------------------------------------------------------------------------------
Online Ref (Unsharded)     50.29   50.29    8.56  109.14  OOM    1.63    8.52   10.15 $  98.64
Online Ref (ZeRO-3)        50.29    6.29    8.56   65.14   OK    1.63    8.52   10.15 $  98.64
LoRA disable_adapter        6.59    0.00    8.56   15.15   OK    1.63    6.39    8.02 $  77.94
Precompute / SimPO         50.29    0.00    8.56   58.85   OK    0.00    8.52    8.52 $  82.83

=== Scenario 3: Reference Model Engineering Strategies (Llama-3-70B on 8x H200 SXM 141G, ZeRO-3, L=1024) ===
Strategy                  Pol(G)  Ref(G)  Dyn(G)  Tot(G)  Fit  Ref(s)  Trn(s)  Tot(s)   $/100k
----------------------------------------------------------------------------------------------
Online Ref (Unsharded)    131.50  131.50   10.54  273.55  OOM    4.25   22.28   26.53 $ 331.63
Online Ref (ZeRO-3)       131.50   16.44   10.54  158.48  OOM    4.25   22.28   26.53 $ 331.63
LoRA disable_adapter       17.23    0.00   10.54   27.77   OK    4.25   16.71   20.96 $ 262.02
Precompute / SimPO        131.50    0.00   10.54  142.04  OOM    0.00   22.28   22.28 $ 278.47
```

![四种参考模型方案对照：预计算省 16% 成本，LoRA 共享基座最省显存](assets/04-dpo-preference/fig-05.svg)

两张表直接划清了工程部署路线：
- **27B 全量偏好对齐（8×H100）**：只要语料离线固定，优先走“预计算标量 `ref_logp` + DPO/IPO/DPO+NLL”或直接切 SimPO，单卡显存压回 58.85 GiB、每 100k 偏好对预算从 $98.64 降到 $82.83（直省 16.0%）。
- **70B 在单节点 8×H200 上的取舍**：全量微调即便彻底清零参考模型，单靠 131.50 GiB 策略静态状态叠加 10.54 GiB 动态峰值仍达 142.04 GiB 触发 OOM（需扩到 16 卡或做优化器卸载）；切到 BF16 LoRA 搭配 `disable_adapter()` 后，单卡显存骤降至 27.77 GiB，单步仅 20.96 秒，每 100k 偏好对只要 $262.02，且在剩余 113 GiB 显存内甚至还能轻松翻倍微批或加长上下文窗口。

### 4.4 场景四：噪声偏好标签下的 KL 漂移对比

最后观察标签翻转噪声分别为 0%、10% 与 20% 时，DPO、IPO 与 SimPO 迭代 160 步后的收敛行为：

```text
=== Scenario 4: Robustness Under Preference Label Noise (160 steps) ===
 Noise% Method    FinalMargin   KL_Proxy  Overfit
-------------------------------------------------
     0% DPO             13.09       6.85   DRIFT!
     0% IPO              5.00       1.00   stable
     0% SimPO           16.49      10.88   DRIFT!
    10% DPO             10.35       4.29   stable
    10% IPO              4.00       0.64   stable
    10% SimPO           12.95       6.71   DRIFT!
    20% DPO              7.69       2.37   stable
    20% IPO              3.00       0.36   stable
    20% SimPO           9.72       3.78   stable
```

![DPO 家族四大变体对照：按噪声水平、长度分布与显存预算选型](assets/04-dpo-preference/fig-04.svg)

结果精准印证了第 2.3 节的理论预测：在高度确定（0% 噪声，例如数学验证对或合成强模型蒸馏对）的数据上，DPO 与 SimPO 的间隔会毫无节制地冲到 13.09 与 16.49，KL 代理漂移飙升至 6.85 与 10.88；而 IPO 无论在 0%、10% 还是 20% 噪声下，全部精准落位在理论不动点 $`5 \times (1 - 2p)`$（5.00、4.00、3.00），KL 始终保持温和有界。因此，面对高质量确定性偏好对或容易过拟合的小规模偏好集（少于 20k 对），优先选用 IPO 或配合早停的 DPO+NLL；面对大规模通用对话偏好集且显存受限时，优先选用 SimPO 或预计算 DPO。

## 第 5 章 超参调优指南与偏好对齐排障表

### 5.1 离线偏好对齐的调参铁律

偏好对齐绝不能照搬 SFT 的超参节奏。由于偏好对比损失直接对整个回复的概率比值做指数级推拉，学习率对 KL 漂移的敏感度比 SFT 高出一个数量级。

![偏好对齐核心超参调优表：小学习率与 NLL 锚定决定收敛上限](assets/04-dpo-preference/fig-06.svg)

1. **学习率必须压低一个数量级**：全量偏好对齐学习率从 $`5 \times 10^{-7}`$ 至 $`1 \times 10^{-6}`$ 起步（LoRA 偏好对齐取 $`5 \times 10^{-6}`$ 至 $`2 \times 10^{-5}`$），全局 Batch Size 通常设为 64 至 128 对，迭代轮数严格控制在 **1 个 Epoch**（极小数据集最多 2 个 Epoch），配合 10% 线性 Warmup 与余弦退火。
2. **用监控四联图判定是否过拟合**：不能只盯着 Training Loss 下降，必须同步观测四个曲线：`logps/chosen`、`logps/rejected`、`rewards/margins` 与独立验证集上的长度均值。健康的偏好训练曲线应当满足：`rewards/margins` 平缓上升、`logps/rejected` 明显下降、`logps/chosen` 保持平稳或微升（绝不持续暴跌）、验证集平均生成长度变化在 ±15% 以内。
3. **优先保证在线同分布偏好对（Iterative / On-Policy DPO）**：离线 DPO 最大的算法上限瓶颈在于分布偏移——如果偏好对是由别的模型（如更强的外部模型）生成的，而当前策略给 `y_w` 和 `y_l` 赋的初始概率都很低，梯度会迅速把模型推离自身流形。工程上最有效的增效手段是做 2 至 3 轮**迭代同分布 DPO**：每轮用当前最新策略采样多条回复，经奖励模型或规则验证器挑出最佳与最差组成新偏好对，再跑下一轮 DPO 或 IPO，其效果常常能逼近在线强化学习，这正是通往第 5 章奖励验证与后续在线 RL 的桥梁。

### 5.2 高频对齐故障与排障对照表

| 线上现象 | 根因定位 | 诊断判据 | 解决方案 |
|---|---|---|---|
| Loss 与验证准确率达 99%，但模型生成胡言乱语或代码逻辑崩坏 | 正负样本高耦合触发似然坍塌，或学习率过大导致 KL 失控 | 日志显示 `logps/chosen` 较初始步下跌超过 0.5 nat/tok | 学习率减半、加权重 0.1 至 0.25 的 NLL 锚定项，或改用 IPO 限制靶心 |
| 对齐后模型回答变得极其冗长，动辄输出上千字废话 | 数据集 `L_w` 显著长于 `L_l`，叠加求和式 DPO 放大长度奖励 | 统计训练集 `mean(len_w) / mean(len_l) > 1.3`，且评测生成长度暴涨 | 切用长度归一化 SimPO，或在采样构造偏好对时对正负样本做长度配平 |
| 8 卡 H100 跑 27B DPO 首步即爆显存 OOM | 参考模型未启用 ZeRO-3 分片，或拼接双倍微批下大词表 Logits 未分块 | 静态显存报告单卡占用超 100 GiB 或算 Loss 瞬间暴增 18 GiB | 离线预计算标量 `ref_logp` 卸载参考模型，并启用 Liger 融合分块 DPO 损失 |
| SimPO 训练到第 0.5 个 Epoch 后突然崩溃、回复变极短 | 缺少参考模型 KL 约束，学习率偏高或间隔 `gamma` 设得过大 | `avg_logp` 剧烈震荡，生成平均长度跌破原 SFT 一半 | 将学习率降至 $`3 \times 10^{-7}`$ 至 $`5 \times 10^{-7}`$，`gamma` 下调至 0.3 至 0.5，或加轻度 NLL 正则 |
| 预计算 `ref_logp` 训练启动后 Margin 从第一步起就严重偏离 0 | 预计算阶段与训练阶段使用了不同的对话模板、截断长度或精度设置 | 取 10 条样本核对第 0 步 `policy_logp - ref_logp`，绝对误差超过 $`10^{-2}`$ | 严格固化预计算与训练两端的同一套分词器、掩码规则与 BF16 权重检查点 |
| 数学或代码偏好对齐后，模型在通用对话风格上明显退化 | 偏好数据集过度单一，且未混入通用指令或未控住 `beta` | 通用基准评测下降超 2%，而数学偏好对 Margin 冲过 10 | 增大 `beta`（如 0.1 调至 0.2）、改用 IPO 设有限靶心，或混入 20% 通用偏好对 |

## 第 6 章 上线前核对清单、代码练习与自测

### 6.1 上线前核对清单

| 检查项 | 验收标准 |
|---|---|
| 零步对齐校验 | 第 0 步前向检查 `policy_logp` 与 `ref_logp`（无论在线还是离线预计算）之差严格趋近于 0（误差小于 $`10^{-2}`$） |
| 提示词掩码核对 | 仅对回复区间（含结尾 `<|im_end|>`）累加或平均对数概率，提示词前缀严格置 `-100` 不计入偏好奖励 |
| 长度分布审计 | 已统计偏好集 `mean(len_w) / mean(len_l)`；若偏斜超过 1.2 倍，已切换长度归一化算法（如 SimPO）或执行长度配平 |
| 似然坍塌监控 | 训练看板已接入 `logps/chosen`、`logps/rejected`、`rewards/margins` 与验证集回复平均长度四条核心曲线 |
| 参考模型显存压缩 | 离线固定偏好集已优先采用预计算 `ref_logp`、SimPO 或 LoRA `disable_adapter()`，无单卡未分片常驻 Ref |
| 融合词表损失 | 大词表模型已开启分块线性偏好损失，拼接双倍微批下 Logits 峰值低于 3 GiB |

### 6.2 代码练习

在 [`../04-dpo-preference/`](../04-dpo-preference/) 目录下运行全部单元测试与四套仿真器场景，并尝试对比 `--model qwen3.5-35b-a3b` 在 8 卡 H100 上四类参考模型方案的显存变化：

```bash
cd ../04-dpo-preference
python3 -m unittest test_dpo.py -v
python3 sim_dpo.py --scenario all
python3 sim_dpo.py --scenario dynamics
python3 sim_dpo.py --scenario length_bias
python3 sim_dpo.py --scenario ref_memory --model qwen3.8-27b --gpu h100-80g --gpus 8
python3 sim_dpo.py --scenario ref_memory --model qwen3.5-35b-a3b --gpu h100-80g --gpus 8
python3 sim_dpo.py --scenario variants
```

### 6.3 自测题

**1. 为什么在 DPO 训练监控里看到 `rewards/margins` 持续升高且准确率接近 100%，模型线上实际效果却可能已经崩坏？**

- 因为 DPO 的对比梯度只要求 `logp(y_w) - logp(y_l)` 变大，而不约束 `logp(y_w)` 的绝对走势。当优选回复与劣选回复共享高度相似特征时，压低 `logp(y_l)` 的负梯度会顺着共享参数一并拖垮 `logp(y_w)`（似然坍塌）。如 Scenario 1B 实算所示，80 步后 DPO 的间隔升至 +0.370，但 `logp(y_w)` 已下跌 -0.320。必须在监控中紧盯 `logps/chosen`，并通过叠加权重 0.1 至 0.25 的 NLL 锚定项稳住正样本概率。

**2. 同样是有参考模型的离线偏好对齐，为什么在零噪声确定性偏好数据上 IPO 能防止 KL 无界漂移而 DPO 不能？**

- DPO 使用 Logistic 损失 $`-\log\sigma(\beta h)`$，对任意有限隐式差值 $`h`$，其梯度推动力 $`\beta\sigma(-\beta h)`$ 始终严格大于 0；当标签没有噪声翻转时，优化器会无限推高 $`h`$，拉大策略与参考模型的 KL 散度（Scenario 4 中 KL 代理飙升至 6.85）。
- IPO 使用二次回归损失 $`(h - 1/(2\tau))^2`$，把靶心锁定在有限常数 $`h^* = 1/(2\tau)`$（$`\tau=0.1`$ 时为 5.0）；一旦 $`h`$ 超过 5.0，梯度推动力立即变负并主动将策略拉回靶心，使 KL 严格保持有界（KL 代理稳定在 1.00）。

**3. 离线预计算 `ref_logp` 与在线 `LoRA disable_adapter()` 两种去参考模型显存方案各自适合什么工程场景？**

- **离线预计算 `ref_logp`**：适用于静态固定的离线全量偏好微调（如 8×H100 跑 Qwen3.8-27B），只需单遍推理把每对样本的两个标量落盘（100k 对仅占 1.6 MiB），训练期零 Ref 显存、零 Ref 前向耗时，总成本直降 16.0%；但不支持训练中途在线动态变换提示模板或实时采样。
- **LoRA `disable_adapter()`**：适用于显存极其紧缺的大参数模型（如 8×H200 跑 Llama-3-70B，单卡仅需 27.77 GiB，而全量 SimPO 都会以 142.04 GiB 触发 OOM）或动态在线数据流场景，零新增参考权重且享受跳过基座 `dW` 矩阵乘的算力红利，代价是每步仍需执行一次无梯度参考前向。

### 6.4 下一步

本章完整剖析了离线偏好对齐（DPO、IPO、SimPO、DPO+NLL）的数学动力学与参考模型工程账本。但离线偏好对齐始终受限于静态数据集的分布覆盖上限——模型无法主动探索高难度数学题或复杂代码仓库的全新解题路径并获取即时反馈。要真正跨越这一天花板、迈向在策略强化学习（PPO 与 GRPO），系统必须首先拥有可靠、低成本、抗作弊的奖励信号来源。下一章 [RL-05｜算法｜奖励模型与可验证奖励（RLVR）：BT 损失、规则验证器与 Reward Hacking 防护](./05-reward-verifier.md) 将系统拆解神经奖励模型与程序化验证器的构建机制及防钻空子工程防线。

## 参考文献

[1] Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. <https://arxiv.org/abs/2305.18290>

[2] Azar et al. A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). AISTATS 2024. <https://arxiv.org/abs/2310.12036>

[3] Meng et al. SimPO: Simple Preference Optimization with a Reference-Free Reward. NeurIPS 2024. <https://arxiv.org/abs/2405.14734>

[4] Razin et al. Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization. ICLR 2025. <https://arxiv.org/abs/2410.08847>

[5] Pang et al. Iterative Reasoning Preference Optimization (RPO / DPO+NLL). NeurIPS 2024. <https://arxiv.org/abs/2404.19733>

[6] Hugging Face TRL Documentation: DPOTrainer, Precompute Reference Logprobs & Liger Integration. <https://huggingface.co/docs/trl>

---

[在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/04-dpo-preference.ipynb) · 上一章：[RL-03｜基础｜LoRA 与 QLoRA 显存账本：秩选择、NF4 反量化开销与梯度检查点取舍](./03-lora-qlora-ledger.md) · 下一章：[RL-05｜算法｜奖励模型与可验证奖励（RLVR）：BT 损失、规则验证器与 Reward Hacking 防护](./05-reward-verifier.md) · [目录](./README.md)
