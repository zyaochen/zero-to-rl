# RL-06｜算法｜PPO 裁剪与广义优势估计：Actor、Critic、KL 惩罚与价值函数冷启动

> **本篇解决什么问题**：近端策略优化（Proximal Policy Optimization，简称 PPO）是大模型在线强化学习的算法基石，后续所有去 Critic 变体都建立在 PPO 的重要性采样与信赖域裁剪机制之上。本篇拆解 PPO 四模型（Actor、Critic、Reference、Reward）之间的张量流转与显存开销，严格推导双侧裁剪代理目标的梯度开关、长思维链下广义优势估计（GAE）的偏差与方差权衡、Schulman 三类 KL 估计器的统计特性，以及价值函数冷启动对早期策略熵的破坏机理。读完后能够独立诊断 PPO 训练中的裁剪飙升、优势爆炸与价值函数失配问题。
>
> **阅读地图**：第 1 章从策略梯度方差与步长失控引出 PPO 的四模型协同设计；第 2 章完成 PPO 裁剪目标、GAE 递推公式、Schulman k1/k2/k3 KL 估计器以及完整总损失函数的严格数学推导；第 3 章对照 verl、OpenRLHF 与 TRL 的实现细节，重点剖析 Critic 预热、优势白化、序列打包与自适应 KL 控制器；第 4 章运行纯 CPU 模拟器 [`../06-ppo-clip-gae/sim_ppo.py`](../06-ppo-clip-gae/sim_ppo.py) 核算四组量化账本；第 5 章给出生产调参矩阵与排障手册；第 6 章提供核对清单与练习题。
>
> **配套代码与练习**：代码位于 [`../06-ppo-clip-gae/`](../06-ppo-clip-gae/)，包含 [`sim_ppo.py`](../06-ppo-clip-gae/sim_ppo.py) 与 12 项单元测试 [`test_ppo.py`](../06-ppo-clip-gae/test_ppo.py)，零第三方依赖，可直接在 [Colab 练习本](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/06-ppo-clip-gae.ipynb) 中复现全部表格。

**主线衔接**：上一篇 [RL-05｜算法｜奖励模型与 RLVR 可验证奖励](./05-reward-verifier.md) 解决了「如何快速、低成本且防作弊地给每条回复打分」。本篇承接上游送来的标量奖励 $`r(x, y)`$，解决在线策略更新的核心矛盾：既要充分利用每一批昂贵的 Rollout 样本多做几次梯度步，又要防止策略一步迈得太大而彻底崩溃。下一篇 [RL-07｜算法｜GRPO、Dr.GRPO 与 DAPO](./07-grpo-dapo.md) 将沿着本篇算出的四模型显存重担出发，拆解去掉 Critic 网络后的组采样算法演进。

## 导读：五条量化结论

- **PPO 双侧裁剪只截断「推得太猛」的同向梯度，保留「拉回正轨」的纠偏梯度**。在裁剪阈值 $`\epsilon = 0.20`$ 下，当优势 $`\hat{A} = +1.0`$ 且比率 $`r = 1.40`$ 时梯度立刻归零；但当 $`\hat{A} = +1.0`$ 且比率跌到 $`r = 0.65`$ 时，梯度依然完全激活，允许策略把被误伤的好动作拉回来。
- **同一批样本复训超过 2 个 Epoch 后，裁剪比例呈非线性攀升**。按每轮步长标准差 0.09 仿真，复训 1 轮时触界裁剪比例仅 2.7%、近似 KL 为 0.0041；扩到 4 轮时裁剪比例跳至 26.1%；扩到 8 轮时高达 42.8% 的 Token 触碰裁剪边界，有效梯度占比跌至 78.1%。
- **长思维链下套用经典折扣因子 $`\gamma = 0.99`$ 会直接击穿早期 Token 的信用分配**。在长度 $`H = 512`$ 的终端奖励轨迹中，$`\gamma = 0.99, \lambda = 0.95`$ 让首 Token 的有效权重衰减到不足 $`10^{-6}`$、总均方误差飙升至 0.6395；改用无折扣 $`\gamma = 1.00`$ 配合 $`\lambda \in [0.80, 0.95]`$ 后，总误差压低到 0.0756 到 0.0956 的甜点区间。
- **Schulman k3 估计器兼顾无偏、恒非负与低方差，是生产级 KL 惩罚的首选**。在真实 KL 为 0.0312 时，无偏线性估计器 k1 的样本标准差高达 0.2485 且频繁出现负值，而 k3 的均值稳定在 0.0308、标准差压缩到 0.0428（降幅超 82%），且逐样本恒大于等于零。
- **经典四模型 PPO 的静态显存是双模型 GRPO 的整整两倍**。在 ZeRO-3 切分下，Actor（16 B/参数）与 Critic（16 B/参数）再加上 Reference 与 Reward（各 2 B/参数）合计需要 36 B/参数静态状态；Qwen3.8-27B 在 8 张 H100 上单卡静态显存高达 113.2 GiB，直接超出 80 GiB 显存红线 33.2 GiB，即便切掉 RM 保留三模型也仍需 106.9 GiB。

![PPO 四模型在单步内串起采样、打分与双网络更新](assets/06-ppo-clip-gae/fig-01.svg)

## 第 1 章 策略梯度的核心矛盾与四模型架构

大语言模型的自回归生成本质上是一个状态空间极其庞大、奖励极度稀疏的马尔可夫决策过程（MDP）：在时间步 $`t`$，状态 $`s_t = (x, y_{<t})`$ 是提示词拼接已生成前缀，动作 $`a_t = y_t`$ 是从超过 128k 词表中采样出的下一个词元，状态转移是确定性的序列拼接。直到最后一个词元 `<eos>` 输出完毕，环境才给出一个终端标量奖励 $`R(x, y)`$。

如果直接用朴素策略梯度（REINFORCE）更新参数 $`\nabla_\theta J(\theta) = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot R(x, y)]`$，工程上会立刻撞上两堵墙。第一堵墙是**样本效率极低与步长脆弱**：大模型 Rollout 一次生成几千条长序列的算力极其昂贵，如果每批样本只敢做 1 次梯度更新就丢弃，吞吐无法接受；可一旦拿同一批旧策略 $`\pi_{\theta_{\text{old}}}`$ 采样的数据连续更新多步，重要性权重 $`r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)`$ 会在局部高优势词元上指数放大，一步更新就能把语言模型的概率分布彻底推崩，开始胡言乱语或复读乱码。第二堵墙是**高方差信用分配**：整条 4,096 Token 的回复共享同一个终端奖励，如果没有一个准确的逐位置基准值 $`V_\psi(s_t)`$ 扣掉「当前前缀原本就能拿到的期望得分」，梯度估计的方差会大到让优化器在噪声里原地打转。

PPO 给出的工程解法是一套四模型协同架构：

- **Actor（策略网络 $`\pi_\theta`$）**：可训练，负责采样回复并通过裁剪代理目标更新参数，占用完整的 16 B/参数（BF16 权重 + BF16 梯度 + FP32 主权重与 AdamW 一二阶矩）。
- **Critic（价值网络 $`V_\psi`$）**：可训练，通常从标量 RM 或 SFT 底座初始化（替换末尾词表头为标量价值头），预测每个 Token 位置的期望累积回报 $`V_\psi(s_t)`$，同样占用 16 B/参数。
- **Reference（参考策略 $`\pi_{\text{ref}}`$）**：冻结只读，保留初始 SFT 权重，用于在每个位置计算 KL 散度惩罚，防止 Actor 离原始语言能力太远，占用 2 B/参数。
- **Reward（标量奖励模型 $`r_\phi`$）**：冻结只读，负责给完整回复打终端分（若采用 [RL-05](./05-reward-verifier.md) 的 CPU RLVR 判定器，则可省去这 2 B/参数的 GPU 静态权重，构成三模型 PPO-RLVR）。

这四个角色在每一个训练步内按严格顺序协作：Actor 先批量生成回复并记录采样时刻的旧对数概率 $`\log \pi_{\text{old}}`$；接着 Reference、Reward 与 Critic 分别跑一遍前向，产出参考对数概率、终端奖励 $`R`$ 与逐词元估值 $`V_\psi(s_t)`$；随后在 CPU 或轻量 GPU 核上把 KL 惩罚并入每步即时奖励，做一次反向 GAE 递推得到优势 $`\hat{A}_t`$ 与目标回报 $`\hat{R}_t`$；最后将这批轨迹切分为多个 Mini-Batch，对 Actor 和 Critic 联合迭代 1 到 4 个 Epoch。整条链路清晰严密，代价则是显存、通信与初始化调参的三重复杂度。

## 第 2 章 数学推导：双侧裁剪、GAE 递推与三类 KL 估计器

### 2.1 PPO 裁剪代理目标与双侧梯度开关

为了在复用同一批旧采样数据 $`a_t \sim \pi_{\theta_{\text{old}}}`$ 的同时避免求解昂贵的二阶 Fisher 矩阵（TRPO 的做法），Schulman 等人构造了一阶裁剪代理目标函数（Clipped Surrogate Objective）。记第 $`t`$ 个词元的新旧策略概率比为 $`r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\big)`$，目标函数定义为：

$$
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\Big(r_t(\theta)\hat{A}_t,\;\text{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big)\hat{A}_t\Big)\right]
$$

取 `min` 操作的几何含义极其精妙，必须按优势正负分类拆解：

- **正优势情形（$`\hat{A}_t > 0`$，该词元比预期更好）**：优化器希望提高 $`\pi_\theta(a_t \mid s_t)`$ 使 $`r_t`$ 增大。当 $`r_t > 1 + \epsilon`$ 时，裁剪分支 $`(1 + \epsilon)\hat{A}_t`$ 严格小于未裁剪分支 $`r_t\hat{A}_t`$，`min` 选中常数平台，关于 $`\theta`$ 的梯度立刻归零，阻止策略对单个好词元过度自信。反过来，如果某个之前步长导致 $`r_t < 1 - \epsilon`$（好词元的概率意外被压低了），未裁剪分支 $`r_t\hat{A}_t`$ 反而更小，因此 `min` 选中未裁剪分支，梯度保持完全激活，允许优化器把概率拉回安全区。
- **负优势情形（$`\hat{A}_t < 0`$，该词元比预期更差）**：优化器希望压低 $`r_t`$。由于乘以负数会翻转大小关系，当 $`r_t < 1 - \epsilon`$ 时，$`(1 - \epsilon)\hat{A}_t < r_t\hat{A}_t`$，`min` 选中常数平台并截断梯度，防止把该词元的概率一步砸穿到零；当 $`r_t > 1 + \epsilon`$（坏词元概率反而涨了）时，未裁剪分支 $`r_t\hat{A}_t`$ 更负，梯度保持激活以强力纠偏。

![多 Epoch 复训推高裁剪比例，8 轮后超四成样本触界](assets/06-ppo-clip-gae/fig-02.svg)

实际工程中还存在**双裁剪保护（Dual-Clip PPO）**：当 $`\hat{A}_t < 0`$ 且 $`r_t`$ 因为多轮更新或异步延迟变得极大（例如 $`r_t = 10`$）时，未裁剪分支 $`r_t\hat{A}_t`$ 会产生极端巨大的负梯度把参数打爆。因此 verl 和 OpenRLHF 均引入下界常数 $`c > 1`$（典型值 $`c = 3.0`$），在 $`\hat{A}_t < 0`$ 时额外套一层 $`\max\big(L^{\text{CLIP}},\, c\hat{A}_t\big)`$，防止离群样本触发梯度爆炸。

### 2.2 广义优势估计（GAE）与长思维链折扣陷阱

给定 Critic 在每个词元位置给出的估值 $`V_t = V_\psi(s_t)`$ 与即时奖励 $`r_t`$（除末尾位置含终端奖励外，中间位置仅含负的 Token 级 KL 惩罚），第 $`t`$ 步的单步时序差分（TD）残差为：

$$
\delta_t = r_t + \gamma V_{t+1} - V_t
$$

广义优势估计（Generalized Advantage Estimation，简称 GAE）把 1 步 TD 残差到 $`H`$ 步蒙特卡洛（MC）回报按几何衰减因子 $`\gamma \lambda`$ 做指数加权平均：

$$
\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T - 1 - t} (\gamma \lambda)^l\,\delta_{t+l}
$$

展开成反向递推形式只需一次 $`O(T)`$ 扫描即可算完整个序列：

$$
\hat{A}_t = \delta_t + \gamma \lambda \hat{A}_{t+1}, \qquad \hat{A}_T = 0, \qquad \hat{R}_t = \hat{A}_t + V_t
$$

这里藏着传统游戏控制 RL 与大模型推理 RL 之间最大的参数鸿沟。在 Atari 或机器人控制任务里，回合无限长且未来充满环境随机性，经典默认值为 $`\gamma = 0.99, \lambda = 0.95`$。但在大模型推理任务里，整条思维链动辄 $`T = 512`$ 到 $`8,192`$ 个词元，而且真正的对错只在最后一个词元 $`T`$ 才揭晓！如果我们照搬 $`\gamma = 0.99, \lambda = 0.95`$，末端奖励传回开头第 1 个关键决策词元时要乘上衰减系数 $`(0.99 \times 0.95)^{511} \approx 2.1 \times 10^{-14}`$——推理开头的思路转折词元几乎收不到任何来自最终答案的信号，整个优势估计彻底退化为只看 Critic 局部偏置的噪声。

![长链下折扣因子 0.99 会让 GAE 误差激增至 0.64](assets/06-ppo-clip-gae/fig-03.svg)

因此大模型 PPO 必须坚守**无折扣原则**：始终固定 $`\gamma = 1.00`$。在此基础上，$`\lambda`$ 专门控制偏差与方差的权衡：$`\lambda = 0`$ 退化为纯 1 步 TD，方差最小（0.0641）但完全受制于 Critic 估值误差；$`\lambda = 1.00`$ 退化为带基线的全蒙特卡洛回报 $`\hat{A}_t = R - V_t`$，彻底消除了 Critic 自举偏差且首词元权重保持 1.0，但方差高达 0.9025。在常规 512 到 2,048 长度的 RLHF 中，$`\lambda = 0.95`$ 位于均方误差最低谷（0.0956）；而在 8k 到 16k 的超长思维链 RLVR 中，若 Critic 本身难以准确预测几千步后的最终成败，业界常把 $`\lambda`$ 进一步拉高到 0.99 乃至 1.00（即退化为强化学习中的 VinePPO 或去 Critic 思路）。

### 2.3 Schulman 三类 KL 估计器与施加位置

KL 散度定义的是两个分布的期望对数比 $`D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{a \sim \pi_\theta}\!\left[\log \frac{\pi_\theta(a \mid s)}{\pi_{\text{ref}}(a \mid s)}\right]`$。记逆概率比 $`\rho = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)}`$，由于我们只能从采样出的单个词元 $`a_t`$ 上估计期望，Schulman 给出了三种经典单样本估计器：

$$
k_1 = -\log \rho, \qquad k_2 = \frac{1}{2}(\log \rho)^2, \qquad k_3 = (\rho - 1) - \log \rho
$$

三者的数学性质差异非常显著：
- **`k1`**：严格无偏（$`\mathbb{E}[k_1] = D_{\text{KL}}`$），但在单个词元上可正可负（只要 $`\pi_\theta(a_t) < \pi_{\text{ref}}(a_t)`$ 就是负值），导致单样本方差极大。若将其直接作为每步奖励里的负惩罚项，梯度噪声剧烈，甚至在极端采样点诱发数值反向激励。
- **`k2`**：恒非负且方差极低，但它是有偏估计，仅在 $`\pi_\theta`$ 与 $`\pi_{\text{ref}}`$ 极其接近（二阶泰勒展开有效）时近似等于真实 KL；一旦策略在推理训练中走远，k2 会系统性高估真实 KL 散度。
- **`k3`**：利用布雷格曼散度性质，构造控制变量 $`(\rho - 1)`$（注意 $`\mathbb{E}_{a \sim \pi_\theta}[\rho - 1] = \sum_a \pi_\theta(a)\frac{\pi_{\text{ref}}(a)}{\pi_\theta(a)} - 1 = 0`$）。它既保持**严格无偏**，又因 $`e^x - 1 - x \ge 0`$ 对任意实数成立而保证**逐样本恒非负**，同时在中小 KL 区间（$`D_{\text{KL}} \le 0.125`$）把标准差较 k1 压低 63.9% 至 92.9%，在大偏离区间（$`D_{\text{KL}} = 0.320`$）仍可压低 27.7%。

![Schulman k3 无偏恒非负，标准差较 k1 降低 28% 至 93%](assets/06-ppo-clip-gae/fig-04.svg)

除了选对估计器，KL 惩罚的**施加位置**也有两种流派：传统 PPO-RLHF 把 $`-\beta k_1`$ 直接扣减在每个 Token 的即时奖励 $`r_t`$ 里，让它参与 GAE 反向传播，既约束 Actor 也约束 Critic 估值目标；现代框架（如 verl 的 `use_kl_loss=True` 与 DeepSeek 系列）则更偏好把 $`\beta k_3`$ 作为显式正则项直接加进 Actor 的总损失函数中（不污染奖励与 GAE 递推），因为 k3 对 $`\theta`$ 的解析梯度干净且无偏，且能方便地单独跟踪监控。

### 2.4 完整联合目标函数与数值实现细节

把策略裁剪损失、价值裁剪回归损失、显式 k3 KL 正则项以及可选的策略熵奖励合并，得到生产级大模型 PPO 的完整优化目标（其中 $`M_t \in \{0, 1\}`$ 为有效回复掩码，Prompt 区域与 Padding 区域严格置零）：

$$
L^{\text{Dual-CLIP}}_t(\theta) = \begin{cases}
\min\!\big(r_t\hat{A}_t,\;\text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\big), & \hat{A}_t \ge 0 \\[6pt]
\max\!\Big(\min\!\big(r_t\hat{A}_t,\;\text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\big),\; c\hat{A}_t\Big), & \hat{A}_t < 0
\end{cases}
$$

$$
\mathcal{L}_{\text{Actor}}(\theta) = -\frac{1}{\sum_t M_t}\sum_t M_t \left[ L^{\text{Dual-CLIP}}_t(\theta) - \beta\,k_3(\theta; t) + \alpha_{\text{ent}}\,H(\pi_\theta(\cdot \mid s_t)) \right]
$$

$$
\mathcal{L}_{\text{Critic}}(\psi) = \frac{1}{2\sum_t M_t}\sum_t M_t \max\!\left(\big(V_\psi(s_t) - \hat{R}_t\big)^2,\; \big(\text{clip}(V_\psi(s_t),\, V_{\text{old}}(s_t) - \epsilon_v,\, V_{\text{old}}(s_t) + \epsilon_v) - \hat{R}_t\big)^2\right)
$$

在底层张量计算上，大模型词表动辄 128k 到 248k，如果直接把未归一化的 `[B, T, V]` BF16 浮点 Logits 拿去算 `softmax` 再取 `log`，极易因数值精度截断造成新旧对数概率差漂移甚至出现 `NaN`。生产代码遵循三条数值准则：第一，利用在线分块交叉熵（Chunked Cross-Entropy）或 FP32 融合 `log_softmax` 算子直接提取动作词元的 FP32 对数概率，避免在 HBM 上物化庞大的 FP32 完整词表概率矩阵（仅一个 `[8, 4096, 151936]` 的 FP32 矩阵就会瞬间吃掉 18.6 GiB 显存）；第二，计算重要性比率时先对 `log_ratio = log_prob - old_log_prob` 执行区间截断 `clamp(-20.0, 20.0)` 再取 `exp`；第三，反向 GAE 循环严格在 FP32 下执行，按回复掩码跳过填充位置，防止补零位置的无效估值向有效推理前缀倒灌。

```python
# Token 级掩码 GAE 与 Dual-Clip PPO 损失核心逻辑（FP32 数值安全版）
def ppo_actor_step(logp, old_logp, ref_logp, adv, mask, eps=0.2, clip_c=3.0, kl_beta=0.02):
    log_ratio = (logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    pg_loss1 = -adv * ratio
    pg_loss2 = -adv * ratio.clamp(1.0 - eps, 1.0 + eps)
    pg_loss_clip = torch.maximum(pg_loss1, pg_loss2)
    # Dual-Clip: 仅对负优势样本施加下界保护，防止极端 ratio 触发梯度爆炸
    pg_loss_dual = torch.minimum(pg_loss_clip, -clip_c * adv)
    pg_loss = torch.where(adv < 0.0, pg_loss_dual, pg_loss_clip)

    # Schulman k3 显式 KL 正则（恒非负、严格无偏）
    log_rho = (ref_logp - logp).clamp(-20.0, 20.0)
    kl_k3 = (log_rho.exp() - 1.0) - log_rho
    total = (pg_loss + kl_beta * kl_k3) * mask
    return total.sum() / mask.sum().clamp_min(1.0)
```

## 第 3 章 工程机理：Critic 冷启动、显存瓶颈与框架实现对照

### 3.1 Critic 冷启动坍塌与三项稳定化技巧

即使数学公式完全写对，新手第一次跑通 PPO 时仍大概率会遇到「前 30 步奖励不涨反跌、策略熵直线跳水」的惨案。头号元凶就是**价值函数冷启动（Critic Cold Start）**。

原因非常直白：Actor 来自已经精调好的 SFT 模型，对语言分布胸有成竹；而 Critic 虽然通常复用 SFT 或 RM 的主干参数，但它顶部的标量回归线性头（若从 SFT 初始化）往往是随机初始化的，即便从 RM 初始化，RM 只在序列最后一个 `<eos>` 位置受过监督，对序列中间第 10、100、500 个词元的期望回报一无所知。在训练启动的第 1 到第 10 步，Critic 吐出的估值 $`V_\psi(s_t)`$ 与真实回报几乎不相关甚至负相关（解释方差 $`\text{EV} = 1 - \frac{\text{Var}(\hat{R} - V)}{\text{Var}(\hat{R})}`$ 跌到 -0.32）。此时如果立刻放开 Actor 跟着这批充满噪声的优势 $`\hat{A}_t`$ 更新，Actor 相当于蒙着眼睛在随机方向上迈大步，短短 20 步就能把原本高达 0.90 的策略熵砸垮到 0.49，再也探索不出多样推理路径。

![20 步 Critic 预热将解释方差拉至 0.62 并稳住策略熵](assets/06-ppo-clip-gae/fig-05.svg)

主流开源框架（verl、OpenRLHF、TRL）针对 PPO 稳定化沉淀出了四项标准配置：

1. **Critic 预热冻结（Critic Warmup）**：设置 `critic_warmup = 10..20` 步。在这段预热期内，系统正常采样 Rollout、计算奖励与 GAE，但完全冻结 Actor 权重更新（`lr_actor = 0` 或跳过 `actor_optimizer.step()`），只更新 Critic。待 Critic 的解释方差爬升至 0.50 到 0.65 以上后，再解冻 Actor 开始联合训练。
2. **双网络差异化学习率**：Critic 负责追踪不断漂移的策略回报分布，需要更快的响应速度，学习率通常设为 Actor 的 5 到 10 倍（例如 Actor 用 $`1 \times 10^{-6}`$，Critic 用 $`5 \times 10^{-6}`$ 到 $`1 \times 10^{-5}`$）。
3. **价值函数损失裁剪（Value Loss Clipping）**：与 Actor 裁剪对称，将新旧 Critic 预测差限制在 $`[V_{\text{old}} - \epsilon_v,\, V_{\text{old}} + \epsilon_v]`$（典型值 $`\epsilon_v = 0.2`$ 到 $`0.5`$），取裁剪前后的最大均方误差，防止单批离群奖励瞬间拉歪 Critic 预测面。
4. **批内优势白化（Advantage Whitening）**：在每个 Global Batch 或 Mini-Batch 内，对有效回复掩码位置上的优势执行零均值单位方差标准化 $`\tilde{A}_t = (\hat{A}_t - \mu_A) / (\sigma_A + 10^{-8})`$，确保不管上游奖励尺度如何变动，策略梯度的有效步长始终处于同一量级。

### 3.2 主流框架实现对照

| 工程维度 | verl（HybridFlow） | OpenRLHF | TRL（PPOTrainer） |
|---|---|---|---|
| 四模型默认排布 | 支持全共置分时复用或分池部署，Actor 与 Critic 可独立配并行策略 | Ray 独立 Actor 池，Actor、Critic、Ref、RM 按卡池分离 | 早期偏单进程 HF Accelerate，Actor 与 Critic 常共享底座（共享 Backbone） |
| KL 惩罚默认位置 | 支持奖励内扣减（`low_var_kl` 即 k3）或显式 Loss 项（`use_kl_loss`） | 默认奖励内扣减 k1 或 k3，支持自适应 KL 控制器 | 奖励内扣减 k1 或 k3 + 自适应 `target_kl` 调节器 |
| Critic 初始化 | 推荐从 RM 初始化并开启 `critic_warmup` 步冻结 Actor | 强制推荐从 RM 初始化，学习率高于 Actor 5 倍 | 默认从策略底座加 ValueHead（需更长预热） |
| 显存与并行扩展 | FSDP / Megatron 3D 并行 + 参数与优化器卸载，支持百卡 70B | DeepSpeed ZeRO-3 + vLLM 独立引擎，支持大集群 | 适合 7B 到 14B 中小规模实验与快速验证 |

这里需要特别辨析 TRL 早期采用的「Actor 与 Critic 共享底座」方案。共享底座虽然能省掉一套模型权重，但两个目标函数的梯度在底层 Transformer 表示空间里严重打架——策略更新追求放大动作对数概率区分度，价值回归追求平滑标量预测，共享骨干往往导致两者双输。因此生产级大模型 PPO（verl 与 OpenRLHF）清一色坚持 **Actor 与 Critic 物理独立权重**，宁可用 ZeRO-3 与卸载换显存，也不牺牲表征解耦。

### 3.3 序列打包、批次层级与自适应 KL 控制器

除了网络结构解耦，PPO 的训练吞吐与统计稳定性还高度依赖三项系统级细节：

1. **序列打包（Remove Padding / Sequence Packing）**：一个 Rollout 批次内的回复长度从几百到几千不等，若按批次最大长度右补零组成二维矩阵 `[B, L_max]`，Actor、Critic 与 Reference 的四次前向与两次反向计算会有 40% 到 65% 的算力浪费在无效 Padding 词元上。verl 与 OpenRLHF 均默认开启基于 `flash_attn_varlen_func` 的无填充打包（`use_remove_padding=True`）：将多条长短不一的样本拼接为一条一维紧凑序列并附带 `cu_seqlens` 边界数组，在注意力核内严格按序列边界隔离，不仅把训练阶段吞吐提升 1.8 到 2.5 倍，也把峰值激活显存压缩一半以上。
2. **三级批次的语义区分（Global Batch、Mini-Batch 与 Micro-Batch）**：新手配置 PPO 时最常混淆这三个名词。**Rollout Global Batch** 决定每采集一整批在线轨迹的总样本量（例如 512 条提示词）；**PPO Mini-Batch** 决定执行一次优化器权重步进（`optimizer.step()`）消费多少样本——若 Global Batch 等于 Mini-Batch 且 `ppo_epochs = 1`，那么整步处于严格同策略更新（此时 `ratio` 恒等于 1.0，裁剪根本不会触发）；只有当一个 Global Batch 拆成多个 Mini-Batch（例如 4 个，每步做 4 次权重更新）或 `ppo_epochs > 1` 时，后续 Mini-Batch 才真正进入轻微离策略区间并激活 PPO 裁剪机制；**Micro-Batch** 则纯粹是显存受限时用于梯度累积的硬件切分粒度，只要损失归约按全局有效 Token 数加权，改变 Micro-Batch 大小在数学上完全等价。
3. **自适应 KL 控制器（Adaptive KL Controller）**：在标量 RM 驱动的开放域 RLHF 中，固定 $`\beta`$ 很难同时适配训练前期的快速探索与后期的精细收敛。InstructGPT 与 OpenRLHF 提供基于目标散度 $`D_{\text{target}}`$（例如 0.05 到 0.10）的比例控制器：每步结束后计算批次实测散度 $`\bar{D}_{\text{KL}}`$，按误差比例 $`e = \text{clip}((\bar{D}_{\text{KL}} - D_{\text{target}}) / D_{\text{target}}, -0.2, 0.2)`$ 动态更新 $`\beta_{k+1} = \beta_k (1 + e \cdot \eta_{\text{ctrl}})`$。当策略跑得太快时自动拧紧缰绳，当策略趋于保守时温和松绑，避免人工反复重启调整超参。

## 第 4 章 CPU 模拟器实算：四组量化账本

运行配套模拟器复现本章全部四个场景的量化数据：

```bash
python3 ../06-ppo-clip-gae/sim_ppo.py --scenario all
```

### 4.1 场景一：PPO 双侧裁剪与多 Epoch 漂移

```text
=== 场景 1：PPO 裁剪目标双侧截断与多 Epoch 漂移 ===
  Ratio    Adv  Unclipped    Clipped     L_CLIP     梯度激活
----------------------------------------------------------
   0.65    1.0      0.650      0.800      0.650      YES
   0.80    1.0      0.800      0.800      0.800      YES
   1.00    1.0      1.000      1.000      1.000      YES
   1.20    1.0      1.200      1.200      1.200      YES
   1.40    1.0      1.400      1.200      1.200       NO
   0.65   -1.0     -0.650     -0.800     -0.800       NO
   0.80   -1.0     -0.800     -0.800     -0.800      YES
   1.00   -1.0     -1.000     -1.000     -1.000      YES
   1.20   -1.0     -1.200     -1.200     -1.200      YES
   1.40   -1.0     -1.400     -1.200     -1.400      YES

 Epochs  E[|log r|]   Approx KL     Clip比例       有效梯度比例
--------------------------------------------------------
      1      0.0720      0.0041       2.7%        98.6%
      2      0.1016      0.0080      11.2%        94.7%
      4      0.1433      0.0161      26.1%        87.4%
      8      0.2026      0.0319      42.8%        78.1%
```

对照上半表可以逐行验证双侧截断逻辑：只有比率 1.40 且优势 +1.0 以及比率 0.65 且优势 -1.0 两行的梯度开关关闭，其余八种状态全部保留梯度。下半表则给出了调整 `ppo_epochs` 的硬指标：当复训轮数从 1 轮加到 2 轮时，近似 KL 仍控制在 0.0080、有效梯度高达 94.7%，属于高性价比复用区间；可一旦盲目加到 4 轮甚至 8 轮，裁剪比例直冲 26.1% 到 42.8%，说明几乎一半 Token 都在原地空跑无效反传，此时应该果断缩减 `ppo_epochs` 或调低学习率。

### 4.2 场景二：长思维链下的 GAE 偏差与方差账本

```text
=== 场景 2：GAE(gamma, lambda) 长链信用保留与偏差-方差权衡（H=512） ===
  gamma  lambda      首Token权重     Bias^2   Variance       总MSE
----------------------------------------------------------------
   0.99    0.95      0.000000     0.5494     0.0901     0.6395
   1.00    0.00      0.000000     0.1225     0.0641     0.1866
   1.00    0.80      0.000000     0.0049     0.0707     0.0756
   1.00    0.95      0.000000     0.0003     0.0953     0.0956
   1.00    0.99      0.005883     0.0000     0.2256     0.2256
   1.00    1.00      1.000000     0.0000     0.9025     0.9025
```

这张表精确刻画了超参数敏感度：把 `gamma` 从 1.00 下调仅仅 0.01 到 0.99（保持 `lambda = 0.95`），总均方误差立刻从 0.0956 暴涨 6.7 倍到 0.6395，而且几乎全部来自无法靠增大 Batch Size 消除的平方偏差（0.5494）。再看 `gamma = 1.00` 内部：当 Critic 具备中等精度（偏差 0.35、噪声标准差 0.25）时，平滑因子在 0.80 到 0.95 之间把总 MSE 压在 0.0756 到 0.0956，远胜纯蒙特卡洛（0.9025）；但这也反过来暴露了一个前提——如果进入几千 Token 的超长推理且 Critic 很难学准，那么想把信用一路传回开头，就不得不把 `lambda` 推向 0.99 乃至 1.00，从而承受接近 0.90 的高方差。这正是下一章去 Critic 路线崛起的历史伏笔。

### 4.3 场景三：Schulman KL 估计器与 Critic 预热效应

```text
=== 场景 3：Schulman KL 估计器方差对照与 Critic 预热效应 ===
 True KL   k1 Mean   k1 Std   k2 Mean   k2 Std   k3 Mean   k3 Std
------------------------------------------------------------------
  0.0050    0.0062   0.0999    0.0050   0.0070    0.0050   0.0071
  0.0312    0.0295   0.2485    0.0313   0.0433    0.0308   0.0428
  0.1250    0.1156   0.4998    0.1316   0.1841    0.1242   0.1806
  0.3200    0.3293   0.7988    0.3732   0.5276    0.3187   0.5776

  Step     EV(冷启动)    EV(20步预热)     熵(冷启动)    熵(20步预热)
--------------------------------------------------------
     1      -0.322        0.002      0.871       0.900
     5      -0.218        0.210      0.767       0.900
    10      -0.102        0.399      0.657       0.900
    20       0.088        0.624      0.492       0.900
    40       0.347        0.788      0.303       0.754
    80       0.590        0.837      0.175       0.581
   120       0.675        0.840      0.148       0.498
```

上半表清楚展示了三大估计器的分水岭：当真实 KL 为 0.3200 时，k2 的样本均值已经严重高估到 0.3732（偏差 +16.6%），k1 的标准差高达 0.7988，唯有 k3 的均值紧贴真值（0.3187）且方差远低于 k1。下半表则定量复现了 Critic 冷启动的破坏力：不做预热时，前 10 步 Critic 解释方差全是负数（-0.322 到 -0.102），连累策略熵在 120 步时跌至 0.148（几近确定性输出）；而仅仅多花 20 步冻结 Actor 先预热 Critic，解冻瞬间解释方差就达到 0.624，第 120 步不仅解释方差高出 0.165（0.840 对比 0.675），策略熵也稳稳维持在 0.498 的健康探索区间。

### 4.4 场景四：PPO 四模型 ZeRO-3 静态显存账本

```text
=== 场景 4：PPO 四模型 vs 三模型 vs GRPO 双模型单卡静态显存账（ZeRO-3） ===
模型                卡数    PPO-4模型(GiB)  PPO-RLVR(GiB)   GRPO-2模型(GiB)    H100余量    H200余量
----------------------------------------------------------------------------------------
Qwen3-8B           8            34.3           32.4            17.2     45.7G    106.7G
Qwen3.8-27B        8           113.2          106.9            56.6    -33.2G     27.8G
Qwen3.8-27B       32            28.3           26.7            14.1     51.7G    112.7G
Llama-3-70B       32            74.0           69.9            37.0      6.0G     67.0G
Llama-3-70B       64            37.0           34.9            18.5     43.0G    104.0G
```

![PPO 四模型静态显存是 GRPO 两倍，27B 八卡击穿 H100](assets/06-ppo-clip-gae/fig-06.svg)

这组显存数字直接决定了集群的起步门槛。注意对比「PPO 四模型」与「PPO-RLVR 三模型」：即便把标量 RM 搬到 CPU 沙箱，单卡静态显存也只减少了 5.6%（例如 27B 八卡仅从 113.2 GiB 降到 106.9 GiB），因为真正吃显存的大户是 **Critic 网络的 16 B/参数优化器与梯度状态**（占四模型总静态显存的 44.4%）。对于 Llama-3-70B 在 32 张 H100 上的场景，PPO 四模型单单静态状态就吞掉 74.0 GiB，留给前向激活值、重计算临时缓冲与推理 KV Cache 的余量只剩可怜的 6.0 GiB，必然触发 OOM；必须要么把集群翻倍到 64 卡、要么换用 H200 141G、要么像下一章那样彻底砍掉 Critic（直接把静态显存腰斩到 37.0 GiB）。

## 第 5 章 生产调参策略与典型排障诊断手册

在真实百卡 PPO 任务中，光看总奖励曲线往往为时已晚，必须把监控面板拆解为 **Clip Fraction、Approx KL、Critic Explained Variance、Policy Entropy 与 Grad Norm** 五条生命线联合研判。

| 异常现象 | 核心观测信号 | 根因定位 | 工程处置与调参 |
|---|---|---|---|
| 训练初期奖励停滞且策略熵骤降 | 前 20 步 Critic EV 小于 0.2，Entropy 从 0.9 跌破 0.3 | Critic 冷启动噪声破坏了 Actor 初始分布 | 强制设置 `critic_warmup = 15..25`；从训练好的 RM 初始化 Critic；调高 Critic 学习率至 Actor 的 5 倍 |
| Clip Fraction 持续大于 30%，训练震荡 | `approx_kl > 0.03`，Actor 梯度范数尖峰频发 | 学习率过大、Mini-Batch 过小或 `ppo_epochs` 过多 | 把 `ppo_epochs` 降至 1 到 2；Actor 学习率减半至 $`5 \times 10^{-7}`$；开启 `target_kl` 早停机制（超过阈值即终止当前步剩余 Epoch） |
| 策略 KL 纹丝不动，奖励始终在基线徘徊 | `approx_kl < 0.0005`，`clip_frac < 0.5%` | KL 惩罚系数 $`\beta`$ 过大或奖励尺度未经白化 | 把 $`\beta`$ 降至 0.01 到 0.04（RLVR 场景可降至 0.001）；开启批内优势白化；检查优势掩码是否误把回复区全置零 |
| Critic 损失降到 0 但真实奖励无起色 | Critic EV 虚高在 0.95 以上，但生成回复趋同 | 奖励本身退化为常数（全部满分或零分），Critic 只需输出常数即可零误差 | 排查上游提示词难度分布与 Verifier 逻辑，过滤全同样本，提高采样温度恢复多样性 |
| Actor 反传偶发 NaN 或 Loss 突增千倍 | 负优势极端离群词元出现 $`r_t > 20`$ | 缺少 Dual-Clip 下界保护或 BF16 指数溢出 | 启用 Dual-Clip（`clip_ratio_c = 3.0`）；在 `exp(log_p - old_log_p)` 前将对数比做 `clamp(-20, 20)` 保护；全链路对数概率计算保持 FP32 |

针对大模型 PPO 的起步超参模板，推荐从以下保守基线出发，再按曲线反馈微调：

- 折扣与平滑：$`\gamma = 1.00`$，常规对话 $`\lambda = 0.95`$，长链推理 $`\lambda = 0.98 \sim 1.00`$。
- 裁剪与轮数：$`\epsilon = 0.20`$，Dual-Clip $`c = 3.0`$，`ppo_epochs = 1..2`，单步 Mini-Batch 数设为 2 到 4 个。
- 学习率与预热：Actor $`5 \times 10^{-7} \sim 1 \times 10^{-6}`$，Critic $`5 \times 10^{-6} \sim 1 \times 10^{-5}`$，`critic_warmup = 15..20` 步。
- KL 约束：采用 Schulman k3 估计器直接并入 Actor Loss，标量 RM 场景 $`\beta \in [0.02, 0.10]`$，RLVR 场景 $`\beta \in [0.001, 0.01]`$。

### 5.2 三组典型故障曲线复盘与定位路径

在真实训练任务中，多项异常信号往往交织出现，只看单一指标容易误判。以下结合常见规模（8B 到 70B）的线上排查轨迹，给出按时间线逐步收敛根因的三组实战案例：

1. **案例一：8B 对话对齐任务前 15 步奖励跌穿 SFT 基线，回复退化为极短敷衍句**。拉取五条生命线日志后发现：第 1 到 10 步的 `critic_explained_variance` 徘徊在 -0.40 到 -0.15，同时 `policy_entropy` 从 0.92 直线跳水到 0.31，`response_length` 从 480 Token 断崖跌至 90 Token。根因非常明确——该任务直接用 SFT 底座加随机线性头初始化 Critic 且把 `critic_warmup` 设成了 0，导致随机初始化的价值头给前几批正常长回复打出了极不准确的负优势，策略为了躲避莫名其妙的负梯度，迅速学会把回复缩到最短以逃避惩罚。修复措施是改由已训好的标量 RM 初始化 Critic 并开启 20 步冻结预热，重启后第 20 步解释方差升至 0.61，奖励曲线平稳抬升。
2. **案例二：27B 数学推理任务开启长上下文 4k 训练，500 步后准确率毫无长进，但 Critic 损失持续下降**。检查日志时，`clip_frac` 稳定在 8%，`approx_kl` 稳定在 0.012，表面看一切健康；但把逐 Token 的优势绝对值按位置画成热力图后发现，回复末尾 200 个 Token 的优势幅值高达 0.85，而前 1,500 个推理思路铺垫 Token 的优势幅值几乎全部贴近 0.001。排查配置脚本才发现沿用了旧版游戏 RL 模板里的 `gamma = 0.99`，导致末端正确信号经过几百步反向 GAE 衰减殆尽，Actor 实际上只学到了如何把最后一步答案格式写规范，完全没有学会前面的思路推导。将 `gamma` 改为 1.00 并把 `lam` 提到 0.98 后，前 1,500 个推理词元重新获得有效梯度，数学测试集在 300 步内跳升 11 个百分点。
3. **案例三：70B 多轮任务为提升样本复用率把 `ppo_epochs` 从 1 改成 4，第 80 步突然触发梯度爆炸并输出乱码**。回看崩溃前 10 步监控：`clip_frac` 从第 1 个 Epoch 的 3% 一路飙到第 4 个 Epoch 的 39%，同一批数据的末轮 `approx_kl` 突破 0.045，随后出现若干负优势离群词元的新旧比率冲破 15.0，直接把 BF16 梯度范数推至 `inf`。将 `ppo_epochs` 回调至 1 到 2，同时启用 Dual-Clip 下界保护（`clip_ratio_c = 3.0`）并挂载 `target_kl = 0.02` 的自动早停触发器，集群连续跑满 1,500 步再无数值尖峰。

此外，在多卡分布式训练中还要定期核对 **Critic 梯度范数与价值回归残差分布**。若某个奖励域存在极端异常值（例如个别人工规则失误打出 +100 分），单批均方误差会把 Critic 权重瞬间拉偏，进而通过 GAE 污染后续数十步的全部优势估计。生产实践通常在送入 GAE 前对原始奖励执行温和截断（如 `clamp(-5.0, 5.0)`）或维护滑动均值方差归一化器（Running Reward Normalizer），同时保证 Critic 优化器同样配置 `max_grad_norm = 1.0` 与 FP32 主权重，让 Actor 与 Critic 两条梯度通道始终保持同等强度的数值防线。

## 第 6 章 上线核对清单、代码练习与自测题

### 6.1 上线核对清单

- [ ] **精度与数值保护**：所有新旧对数概率差 `log_prob - old_log_prob` 均在 FP32 下计算并施加安全裁剪范围，Actor 已启用 Dual-Clip（$`c = 3.0`$）与梯度范数裁剪（`max_grad_norm = 1.0`）。
- [ ] **无折扣与掩码核验**：确认 `gamma = 1.0`，且 Prompt 区域与 Padding 区域的 Loss Mask、Advantage Mask、KL Mask 严格置 0，仅在有效 Response Token 上聚合与白化。
- [ ] **Critic 冷启动防护**：Critic 与 Actor 权重物理独立，已配置 `critic_warmup` 并在看板上线 `explained_variance` 指标，确认 Actor 解冻前 EV 已稳定转正。
- [ ] **KL 估计器选型**：统一使用无偏恒非负的 k3 估计器，避免用 k1 直接作为高方差奖励噪声项或用 k2 在高 KL 区间引入系统高估。
- [ ] **四模型显存余量**：按 ZeRO-3 静态显存（36 B/参数，RLVR 三模型为 34 B/参数）提前算清每卡 HBM 占用，留足至少 25% 显存给反向激活值与 Rollout KV Cache（具体卸载与共置调度见 [RL-09](./09-colocate-disagg.md)）。

### 6.2 配套代码练习

1. 在 [`../06-ppo-clip-gae/sim_ppo.py`](../06-ppo-clip-gae/sim_ppo.py) 中修改 `simulate_gae_tradeoff(horizon=4096)`，对比在 4k 长度下 `gamma=0.999` 与 `gamma=1.00` 的首 Token 权重差异，体会为什么即便 0.999 在长思维链里也会造成显著衰减。
2. 扩展 `ppo_surrogate` 函数加入 Dual-Clip 参数 `c = 3.0`，验证当 `advantage = -1.0` 且 `ratio = 5.0` 时目标值如何被安全截断在 -3.0 并关闭梯度。
3. 在 `simulate_ppo_memory_ledger` 中加入 `qwen3.5-35b-a3b`（总参 35B、激活 3B），核对 MoE 模型在 PPO 四模型下的静态显存由总参数量决定这一事实，并计算 16 张 H100 上是否发生显存溢出。

### 6.3 自测题

1. 当优势 $`\hat{A}_t > 0`$ 且新旧策略概率比 $`r_t = 0.65`$（低于下界 $`1 - \epsilon = 0.80`$）时，PPO 裁剪目标是否会截断梯度？请从 `min` 表达式与直觉两方面解释原因。
2. 为什么在终端奖励场景下，把 Critic 的学习率设得与 Actor 一样小往往会拖慢甚至搞砸整场 PPO 训练？
3. 在 Schulman 的 k1、k2、k3 三个估计器中，为什么 k3 加入了一个看似多余的 $`(\rho - 1)`$ 项就能同时做到严格无偏、恒非负且方差大幅下降？

---

[目录](./README.md) ｜ [上一章](./05-reward-verifier.md) ｜ [下一章](./07-grpo-dapo.md) ｜ [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/06-ppo-clip-gae.ipynb)
