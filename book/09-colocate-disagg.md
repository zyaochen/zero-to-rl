# RL-09｜系统｜共置与分离显存调度：Sleep Mode、参数卸载与卡池配比算账

> **本篇解决什么问题**：确定了系统大框架后，一线工程团队在上线第一天立刻撞上的两道现实难题是「共置为什么一跑就 OOM」以及「分离部署到底该按几比几切卡、多大集群才划算」。在共置模式下，单张 H100 80 GiB 既要装下 FSDP 的参数、梯度与 AdamW 优化器状态，又要给推理引擎留出权重与几十 GiB 的长序列 KV Cache，硬塞必然溢穿；而转向分离部署后，卡池配比只要偏离算力重心 10%，另一半集群就会严重饿死。本篇基于 `CuMemAllocator` 虚拟内存睡眠机制（Sleep Mode Level 1 与 Level 2）、PCIe Gen5 双向卸载带宽模型、连续最优配比公式与单位有效 Token 美元成本模型，帮你把共置与分离的显存、耗时与财务三本账一次算透。
>
> **阅读地图**：第 1 章拆解共置模式下训练态与推理态的显存硬碰撞；第 2 章推导 Sleep Mode 两级释放、PCIe 切换时间开销、分离池最优配比闭式解以及每百万有效 Token 成本交叉模型；第 3 章深挖 vLLM 与 SGLang 的 `CuMemAllocator` 虚拟地址保留机理与 FSDP 参数优化器分级卸载实现；第 4 章通过纯 CPU 模拟器 [`../09-colocate-disagg/sim_placement.py`](../09-colocate-disagg/sim_placement.py) 复现四组量化账本；第 5 章给出 OOM 排障、PCIe 争用与弹性扩缩容手册；第 6 章提供核对清单与练习题。
>
> **配套代码与练习**：代码位于 [`../09-colocate-disagg/`](../09-colocate-disagg/)，包含 [`sim_placement.py`](../09-colocate-disagg/sim_placement.py) 与 11 项单元测试 [`test_placement.py`](../09-colocate-disagg/test_placement.py)，零第三方依赖，可直接在 [Colab 练习本](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/09-colocate-disagg.ipynb) 中运行。

**主线衔接**：上一篇 [RL-08｜系统｜RL 训练系统架构](./08-hybrid-engine-arch.md) 从宏观视角厘清了 verl 共置重切、OpenRLHF 同步分离与 slime 异步分离三大拓扑的吞吐分水岭。本篇把镜头拉近到显存分配器、PCIe 总线和财务预算表，解答「共置如何做到不 OOM 且切换极快」与「分离卡池怎么配比才最省钱」。下一篇 [RL-10｜系统｜权重同步机制](./10-weight-sync.md) 将继续深挖训推切换瞬间最关键的一环——跨卡与跨机参数同步的通信带宽优化。

## 导读：五条量化结论

- **朴素共置与仅清 KV 的 Sleep L1 均会在 27B 与 70B 上直接击穿 H100 80 GiB，唯有 Sleep L2 全释放才能安全运行**。在 8 张 H100 上共置 Qwen3.8-27B（Rollout TP2），朴素共置峰值显存高达 107.4 GiB、Sleep L1 仍达 91.4 GiB（双双 OOM）；开启 Sleep L2 释放推理权重物理页并配合 FSDP 卸载后，训练态峰值骤降至 66.8 GiB，推理态 KV 余量同步扩至 50.9 GiB（支持 101 条 4k 并发序列）。
- **依托 PCIe Gen5 与虚拟地址保留，Sleep L2 双向切换开销在 8k 长序列下被摊薄至 2.6% 以内**。按单卡有效双向带宽 42 GB/s 测算，Qwen3-8B（8 卡）单步总切换耗时 1.22 秒，Llama-3-70B（64 卡）仅 1.51 秒；在 2k 短序列下占比 3.1% 到 8.2%，进入 8k 长思维链后占比骤降到 0.9% 到 2.6%，几乎可忽略。
- **分离卡池存在唯一最优配比 $`r^* = C_{\text{gen}} / (C_{\text{gen}} + C_{\text{train}})`$，任一侧偏移都会迅速引发另一侧饿死**。在单步生成 2,400 卡秒、训练 800 卡秒的 64 卡分离集群中，最优配比为 48:16（步时 52.0 秒，利用率 96.2%，吞吐 5,041 tok/s/GPU）；若错配为 32:32，步时立刻恶化到 77.0 秒（利用率跌至 64.9%）；若矫枉过正配成 56:8，训练侧反向成为瓶颈，步时飙升到 102.0 秒（利用率暴跌至 49.0%）。
- **8 卡低偏斜场景是共置的黄金主场，32 卡以上或高长度偏斜场景则全面转向异步分离胜出**。按 H100 每小时 $2.80 折算每百万有效回复 Token 成本：8 卡低偏斜（P99 相对 P50 为 1.5 倍）下共置成本最低（$0.1812 对比异步分离 $0.1997）；当集群扩至 64 到 512 卡且面临 4 倍重尾长度偏斜时，异步分离成本稳守 $0.1801 到 $0.1877，比共置（$0.2632 到 $0.2803）直降 32% 到 33%。
- **无流水重叠的纯同步分离在全部规模与偏斜象限下均为最贵反模式**。由于两套独立卡池在每一步内轮流干等，同步分离的每百万 Token 成本始终高悬在 $0.3346 到 $0.4459，比同规模异步分离贵出 88% 到 123%，工程选型中应彻底规避。

![Sleep L2 释放推理权重后 27B 八卡峰值从 107G 降至 67G](assets/09-colocate-disagg/fig-01.svg)

## 第 1 章 共置模式的显存硬碰撞：双引擎常驻导致单卡溢穿

上一篇看到，在 8 到 32 卡中小规模或严格 0 滞后同策略场景下，全卡共置（Colocate）拥有极高的硬件复用率，因为每张 GPU 既参与 Rollout 又参与 Train，不存在拆池造成的算力割裂。然而，只要你尝试在同一进程组里直接把 FSDP 训练引擎与 vLLM 或 SGLang 推理引擎同时初始化到一张 H100 80 GiB 显卡上，几乎 100% 会在第一步反向传播或者第一波 KV Cache 分配时遭遇 `CUDA out of memory`。

这背后的显存冲突来自五块刚性占用在时间轴上的重叠叠加：

1. **训练态静态分片（$`M_{\text{train}}`$）**：BF16 权重（2 B）+ BF16 梯度（2 B）+ FP32 主权重与 AdamW 一二阶矩（12 B），共 16 B/参数，经 ZeRO-3 均匀切分到 $`W`$ 张卡。以 Qwen3.8-27B 跑 8 卡为例，单卡静态训练状态高达 $`27 \times 10^9 \times (16 / 8) / 2^{30} = 50.3\;\text{GiB}`$。
2. **推理态权重副本（$`M_{\text{rollout}}`$）**：推理引擎按张量并行度 $`\text{TP}`$ 持有连续内存排布的 BF16 权重（往往还经过 QKV 融合与 GEMM 布局转置，无法与 FSDP 扁平分片直接共享底层指针）。Qwen3.8-27B 在 TP2 下单卡再吃走 $`25.1\;\text{GiB}`$。
3. **训练反向激活值（$`M_{\text{act}}`$）**：即使开启梯度重计算与 FlashAttention，长序列微批的前向中间激活与词表交叉熵临时张量仍需 10 到 16 GiB 缓冲。
4. **推理 KV Cache 池（$`M_{\text{kv}}`$）**：vLLM 与 SGLang 启动时会贪婪预占剩余全部可用显存（默认 `gpu_memory_utilization = 0.85..0.90`）用于 PagedAttention KV 块池。在长推理下，KV 池越大，并发批 $`b_{\text{conc}}`$ 越高，Decode 吞吐越快。
5. **CUDA 上下文与分配器碎片预留（$`M_{\text{res}}`$）**：PyTorch Caching Allocator、NCCL 通信缓冲区与 CUDA Graph 静态捕获区通常吃掉 3 到 5 GiB 不可压缩底噪。

把这五块直接相加，Qwen3.8-27B 在 8 卡 H100 上需要 $`50.3 + 25.1 + 12.0 + 16.0 + 4.0 = 107.4\;\text{GiB}`$，比 80 GiB 物理上限整整超标 27.4 GiB。更糟的是，即使在训练开始前手动调用 `torch.cuda.empty_cache()`，PyTorch 缓存池释放掉的内存依然可能与推理引擎预留的 KV 块交错碎片化，导致推理态只剩 0.6 GiB 可用 KV 余量——连 2 条 4k 序列都并发不起来，吞吐直接退化为单条串行解码。

破解显存碰撞的唯一出路，是把空间共存彻底改为**时间独占**（Time-Division Multiplexing）：Rollout 期间把全部 FSDP 训练态腾挪出 HBM，让推理引擎独享接近 100% 的显存扩充 KV 池；进入 Train 之前，再把推理引擎的 KV Cache 与权重物理页彻底归还给 CUDA 驱动，让训练引擎独享整张 HBM 跑大微批反传。

![共置模式借 Sleep L2 与 FSDP 卸载在同卡分时独占显存](assets/09-colocate-disagg/fig-02.svg)

## 第 2 章 数学模型：切换开销、最优配比与财务盈亏交叉点

### 2.1 Sleep Mode 分级显存峰值与 PCIe 切换账本

将共置显存调度划分为三个演进层级，其训练态单卡 HBM 峰值与推理态可用 KV 余量满足严格的不等式递减：

$$
\begin{aligned}
M_{\text{peak}}^{\text{naive}} &= M_{\text{train}} + M_{\text{rollout}} + M_{\text{act}} + M_{\text{kv,min}} + M_{\text{res}} \\
M_{\text{peak}}^{\text{L1}} &= M_{\text{train}} + M_{\text{rollout}} + M_{\text{act}} + M_{\text{res}} \\
M_{\text{peak}}^{\text{L2}} &= M_{\text{train}} + M_{\text{act}} + M_{\text{res}} + M_{\text{meta}}
\end{aligned}
$$

其中 `Sleep Level 1` 只销毁易失的 KV Cache 池（训练期间推理权重仍留在 HBM，约占 15 到 33 GiB），而 `Sleep Level 2` 进一步把推理权重从物理 HBM 卸载或释放，仅留不足 0.5 GiB 的虚拟地址元数据。进入 Rollout 阶段时，再通过 FSDP Offload 将 16 B/参数的训练态换出到主机锁页内存（Pinned CPU RAM），使推理态可用 KV 余量统一扩大到 $`M_{\text{kv,avail}} = M_{\text{HBM}} - M_{\text{rollout}} - M_{\text{res}}`$。

时间独占需要付出明确的切换代价：每一步训推往返都要跨 PCIe 总线完成一次 FSDP 状态换出与换入，以及推理权重的睡眠与唤醒。设单卡有效双向 PCIe 带宽为 $`B_{\text{pcie}}`$（PCIe Gen5 x16 理论单向 64 GB/s，考虑 8 卡共享双路 CPU 内存控制器与 NUMA 争用，实际可持续有效带宽约 42 GB/s），则单步切换耗时为：

$$
T_{\text{switch}} = \frac{2\,M_{\text{train}} + 0.5\,M_{\text{rollout}}}{B_{\text{pcie}}} + T_{\text{wake\_meta}}
$$

其中 $`T_{\text{wake\_meta}}`$ 在采用虚拟地址保留机制（避免 CUDA Graph 重新录制）时仅需 0.25 秒；如果底层引擎不支持地址保留而被迫销毁重建推理实例与重录 CUDA Graph，这项额外惩罚会飙升到 4 到 12 秒。由占比公式 $`\eta_{\text{switch}} = T_{\text{switch}} / (T_{\text{step}} + T_{\text{switch}})`$ 可知，切换耗时是固定常数，响应长度越长、单步计算越重，它在整步里的占比就越微不足道。

### 2.2 分离模式的最优卡池配比闭式解

转向空间分离（Disaggregated）后，总 GPU 数 $`N`$ 被切分为生成池 $`N_{\text{roll}}`$ 与训练池 $`N_{\text{train}} = N - N_{\text{roll}}`$。记完成一步有效数据所需的推理总卡秒（GPU-seconds）为 $`C_{\text{gen}}`$，训练与 Logprob 总卡秒为 $`C_{\text{train}}`$。在异步流水线重叠执行下，两池各自耗时分别为 $`T_{\text{roll}} = C_{\text{gen}} / N_{\text{roll}}`$ 与 $`T_{\text{train}} = C_{\text{train}} / N_{\text{train}}`$，系统有效步耗时受较慢一侧封顶：

$$
T_{\text{async}}(N_{\text{roll}}) = \max\!\left(\frac{C_{\text{gen}}}{N_{\text{roll}}},\;\frac{C_{\text{train}}}{N - N_{\text{roll}}}\right) + T_{\text{sync}}
$$

要使 $`T_{\text{async}}`$ 达到全局极小值、集群利用率冲向理论极限，必须令两池刚好同时完工（$`T_{\text{roll}} = T_{\text{train}}`$），立即解出唯一最优生成卡占比 $`r^*`$：

$$
\frac{C_{\text{gen}}}{N_{\text{roll}}^*} = \frac{C_{\text{train}}}{N - N_{\text{roll}}^*} \implies r^* = \frac{N_{\text{roll}}^*}{N} = \frac{C_{\text{gen}}}{C_{\text{gen}} + C_{\text{train}}}
$$

同时必须留意硬件离散化约束（Quantization Constraint）：$`N_{\text{roll}}`$ 必须是推理张量并行度 $`\text{TP}_{\text{gen}}`$ 的整数倍，$`N_{\text{train}}`$ 必须是训练 3D 并行最小单元（如 $`\text{TP}_{\text{train}} \times \text{PP}_{\text{train}}`$）的整数倍。在 8 卡小集群上，若训练需要 4 卡最小并行单元、推理需要 TP2，你只能选 4:4 或 6:2，很难精确逼近 $`r^* = 75\%`$；而在 64 卡或 512 卡大集群上，离散步进极细，能够精准命中 48:16 或 384:128 的完美均衡点。

### 2.3 三种部署模式的单位有效 Token 美元成本模型

架构选型的最终裁决标准是**产出每百万个有效回复 Token 的总美元账单**（单位美元每百万 Token）。记单张 GPU 的每小时云租用或折旧单价为 $`P_{\text{gpu}}`$（例如 H100 $2.80 每小时，即 $`0.000778`$ 美元每秒），三类架构消耗的集群卡秒构成存在清晰的结构分野：

- **共置模式**：无需拆池，没有离散粒度损失，但每一步必须硬吞下波次重尾因子 $`\kappa_{\text{tail}}`$（P99 相对 P50 偏斜越大，全卡共等气泡越厚）以及 PCIe 双向切换比例 $`\eta_{\text{switch}}(N)`$。
- **同步分离模式**：既吃下了离散配比损耗，又没能靠异步流水隐藏掉跨池等待，两池卡秒按 $`C_{\text{gen}}\kappa_{\text{tail}}/r + C_{\text{train}}/(1-r)`$ 串行叠加，天然承受双倍空转惩罚。
- **异步分离模式**：靠连续流式队列将重尾惩罚压缩了 88%（$`\kappa_{\text{async}} \approx 1 + 0.12(\kappa_{\text{tail}} - 1)`$），并让生成与训练并行重叠；它唯一怕的是 8 卡级小集群下「拆池粒度过粗」带来的配比失衡，以及小规模下跨池权重同步占比偏高。

由此可以预判必然存在一条清晰的**成本盈亏交叉线**：小集群叠低偏斜时，共置以零拆池损耗胜出；一旦集群越过 32 卡门槛，或者步入长思维链、多轮 Agent 的高偏斜区间，异步分离会以压倒性成本优势反超共置。

## 第 3 章 底层工程机理：CuMemAllocator 睡眠与 FSDP 分级卸载

### 3.1 vLLM 与 SGLang 的 Sleep Mode 虚拟地址保留机理

早期共置方案最大的痛点是「销毁推理引擎容易、重建推理引擎太慢」。在 vLLM 与 SGLang 中，为了把 Decode 阶段的 Python 调度开销压到微秒级，引擎启动时会针对几十种不同 Batch Size 录制一整套 CUDA Graph（通常耗时 8 到 25 秒），其中每一条录制好的核函数指令都死死绑定了权重张量和 KV 块的 **GPU 虚拟显存地址（Virtual Address）**。如果用常规的 `del model; torch.cuda.empty_cache()` 释放显存，下次唤醒重新 `cudaMalloc` 拿到的虚拟地址变了，所有 CUDA Graph 全部作废，每走一个训练步都要花十几秒重新录图，吞吐惨不忍睹。

现代推理引擎（vLLM 的 `sleep(level=1/2)` 与 SGLang 的 `release_memory_occupation()`）引入了基于 CUDA 底层虚拟内存管理 API（`cuMemAddressReserve`、`cuMemCreate`、`cuMemMap`、`cuMemUnmap`、`cuMemRelease`）的 **`CuMemAllocator`**，把「虚拟地址空间」与「物理 HBM 显存页」彻底解耦：

1. **初始化阶段**：通过 `cuMemAddressReserve` 向驱动申请一段固定虚拟地址区间，再把物理显存句柄映射到这段虚拟地址上，接着在其上完成权重加载、KV 块池建立与一次性 CUDA Graph 录制。
2. **进入 Sleep Level 1（轻量睡眠）**：对权重物理页执行异步 D2H 备份至 CPU 锁页内存（Pinned Memory），对 KV Cache 区域直接调用 `cuMemUnmap` 和 `cuMemRelease` 归还物理 HBM 页，**但完整保留虚拟地址区间不释放**。
3. **进入 Sleep Level 2（深度睡眠）**：连权重区域也无需备份到 CPU（因为下一阶段训练结束后的新权重本就会直接从 FSDP 经 NVLink 重切覆盖进来，旧权重根本没用！），直接将 KV Cache 与推理权重两块物理内存全部 `cuMemUnmap + cuMemRelease` 归还给 GPU，使推理引擎在训练期间的真实物理显存占用跌到不足 0.5 GiB。
4. **Wake Up 唤醒阶段**：训练完毕后，调用 `cuMemCreate` 重新申领物理页，通过 `cuMemMap` 原封不动地映射回**完全相同的虚拟地址**，接着用新训练好的权重覆盖填满权重区并清空 KV 索引。因为所有张量的虚拟指针地址分毫未变，此前录制好的几十张 CUDA Graph 立刻零开销原地复活，整个恢复元数据操作仅需约 0.25 秒！

### 3.2 FSDP 参数与优化器分级卸载及 Host RAM 防爆

与推理引擎睡眠相呼应，训练引擎（PyTorch FSDP / FSDP2 或 Megatron）在进入 Rollout 之前需要把静态训练态撤出 HBM。工程上分为两档卸载策略：

- **仅卸载优化器状态（`optimizer_offload=True`）**：将占 12 B/参数的 FP32 主权重与 AdamW 一二阶矩异步拷贝到 CPU Pinned Memory，单卡瞬间腾出 75% 的静态训练显存，适合 8B 模型或 H200 141G 等显存宽裕卡型。
- **全量参数加优化器卸载（`param_offload=True, optimizer_offload=True`）**：在 Rollout 启动前连 BF16 参数分片也一并换出，让整张 H100 80 GiB 在推理阶段近乎 100% 奉献给推理权重与超大 KV Cache。

实施大规模卸载时，有一个极其容易被忽视的宿主机瓶颈——**Host CPU RAM 容量与 NUMA 绑核**。以一台 8 卡节点跑 Qwen3.8-27B 为例，全机 FSDP 静态状态总量为 $`27\text{B} \times 16\;\text{B} \approx 402\;\text{GiB}`$；再加上操作系统缓存、PyTorch 数据加载多进程拷贝与临时 pinned 缓冲，单机至少需要 **768 GiB 到 1 TiB 的物理主机内存**，否则在首次 `offload` 时就会直接触发 Linux OOM Killer 把整个训练进程干掉。同时，必须将 8 张 GPU 对应的卸载线程按 PCIe Root Complex 拓扑精确绑定到各自直连的 NUMA 节点内存上（避免跨 UPI 或 QPI 总线远程读写），才能把单卡有效双向传输速度稳住在大致 42 GB/s 以上，不至于掉到 15 GB/s 的跨核争用惨状。

### 3.3 分阶段唤醒协议与共置单步完整显存状态机

在实际把 FSDP 训练引擎与支持 Sleep L2 的推理引擎拼在同一张 H100 80 GiB 显卡上时，还有一个极其致命的**瞬时双峰碰撞点**：如果训练刚刚结束、FSDP 参数分片还留在 GPU HBM 里准备同步权重，此时贸然一步调用 `rollout_engine.wake_up()` 同时恢复推理权重与几十 GiB 的 KV Cache 池，整张显卡会在权重同步前的那一毫秒瞬间 OOM！

开源框架（verl 联合 vLLM 与 SGLang）通过**分标签两段式唤醒**（Tagged Two-Phase Wake-Up）彻底消解了这一瞬时尖峰。整个共置训练步的显存状态机必须严格按以下七个原语顺序推进：

```python
# 共置模式 Sleep L2 + 两段式唤醒完整生命周期（避免权重同步瞬时双峰 OOM）
def colocate_rl_step(actor_fsdp, rollout_engine, prompts):
    # 阶段 1：推理独占显存（FSDP 优化器与参数均在 CPU 锁页内存）
    trajs = rollout_engine.generate(prompts)
    torch.cuda.synchronize()

    # 阶段 2：深度睡眠释放推理权重与 KV 物理页（仅保留 ~0.5 GiB 虚拟地址元数据）
    rollout_engine.sleep(level=2)
    torch.cuda.empty_cache()

    # 阶段 3：从 CPU 锁页内存换入 FSDP 参数与 AdamW 状态，进入训练独占态
    load_fsdp_model_to_gpu(actor_fsdp)
    load_fsdp_optimizer_to_gpu(actor_fsdp.optimizer)
    actor_fsdp.train_step(trajs)

    # 阶段 4：先卸载最占显存的 AdamW 优化器状态（腾出 12 B/param = 75% 训练态）
    offload_fsdp_optimizer_to_cpu(actor_fsdp.optimizer)
    torch.cuda.empty_cache()

    # 阶段 5：一段唤醒——只恢复推理权重物理页，暂不分配 KV Cache！
    rollout_engine.wake_up(tags=["weights"])
    # 在 FSDP 参数与推理权重短暂共存窗口内完成 NVLink 3D 重切分同步
    sync_fsdp_weights_to_rollout(actor_fsdp, rollout_engine)

    # 阶段 6：立刻卸载 FSDP 参数分片，释放全部训练显存
    offload_fsdp_model_to_cpu(actor_fsdp)
    torch.cuda.empty_cache()

    # 阶段 7：二段唤醒——满额申请剩余全部 HBM 建立 PagedAttention KV Cache 池
    rollout_engine.wake_up(tags=["kv_cache"])
```

这套两段式唤醒协议把最紧张的阶段 5 峰值显存从「训练全态 + 推理权重 + 满额 KV」压缩为「仅 FSDP 参数分片（2 B/param 切分） + 推理权重」，使得哪怕是 Qwen3.8-27B 在 8 张 H100 上，阶段 5 的瞬时峰值也只有 $`6.3 + 25.1 + 4.0 = 35.4\;\text{GiB}`$，比 80 GiB 红线足足留出超过一半的安全余量。

### 3.4 异构硬件混部与动态弹性卡池切换

当集群规模进入百卡到千卡量级，空间分离架构还能解锁共置架构无法触及的**异构硬件混部红利**。回顾共享规格表 [`../common/rl_specs.py`](../common/rl_specs.py) 中的硬件参数：

- **Rollout 侧需要极高的 HBM 带宽与大容量显存来撑起长上下文并发 KV 池**，对 FP16 与 BF16 算力密度反而不敏感。例如 H200 SXM 141G 的 HBM3e 带宽高达 4.80 TB/s（比 H100 高 43%）、显存容量大 76%，而每小时租金仅比 H100 高 28.6%（$3.60 对比 $2.80）；对于 8B 到 32B 模型或中小规模 MoE，显存高达 96 GiB、单价仅 $1.40 每小时的 RTX PRO 6000 在单位美元带宽上也极具竞争力。
- **Train 侧属于稠密算力受限负载**，更看重 BF16 与 FP8 Tensor Core 峰值算力以及节点间 NVLink 与 InfiniBand 互联带宽（如 H100 SXM 或 B200 SXM 180G，后者 BF16 算力达 2,250 TFLOPS）。

在异步分离架构下，运维团队可以把「H200 推理池」与「H100 或 B200 训练池」经由高带宽 InfiniBand 参数同步网络直接对接，做到两类芯片各展所长。此外，为了应对训练过程中回复长度从 2k 演化到 12k 引发的配比漂移，新一代调度系统还引入了**弹性混部工作节点（Elastic Hybrid Workers）**：把集群划分为 60% 固定推理卡、20% 固定训练卡和 20% 弹性卡；弹性卡常态下运行推理实例服务 Rollout，当监控到训练侧出现积压或回复长度骤降时，通过 Sleep L2 秒级切换角色加入训练组，无需中断整个集群任务即可平滑追踪理论最优配比 $`r^*`$。

## 第 4 章 CPU 模拟器实算：四组量化账本

运行配套模拟器复现本章全部四组显存、切换耗时、卡池配比与成本账本：

```bash
python3 ../09-colocate-disagg/sim_placement.py --scenario all
```

### 4.1 场景一：共置模式单卡 HBM 峰值与 KV 并发账本

```text
=== 场景 1：共置模式单卡 HBM 峰值与 KV 余量账（H100 80G） ===
模型            调度模式                        训练态GiB      推理权重     峰值HBM   OOM     KV余量    4K并发
--------------------------------------------------------------------------------------------
Qwen3-8B      朴素共置 (双份常驻)                  15.3G     15.3G     62.5G    NO    45.5G      80
Qwen3-8B      Sleep L1 (清KV+卸载优化器)         15.3G     15.3G     46.5G    NO    60.7G     107
Qwen3-8B      Sleep L2 (全卸载+CuMem释放)       15.3G      0.5G     31.8G    NO    60.7G     107
Qwen3.8-27B   朴素共置 (双份常驻)                  50.3G     25.1G    107.4G   YES     0.6G       1
Qwen3.8-27B   Sleep L1 (清KV+卸载优化器)         50.3G     25.1G     91.4G   YES    50.9G     101
Qwen3.8-27B   Sleep L2 (全卸载+CuMem释放)       50.3G      0.5G     66.8G    NO    50.9G     101
Llama-3-70B   朴素共置 (双份常驻)                  32.9G     32.9G     97.8G   YES    10.2G      32
Llama-3-70B   Sleep L1 (清KV+卸载优化器)         32.9G     32.9G     81.8G   YES    43.1G     137
Llama-3-70B   Sleep L2 (全卸载+CuMem释放)       32.9G      0.5G     49.4G    NO    43.1G     137
```

逐行核对 27B（8 卡）与 70B（32 卡）的对比数据极具震撼力：仅开启 Sleep L1 清掉 KV Cache，虽然把推理态的 KV 余量救活到了 50.9 GiB 和 43.1 GiB，但一进入训练阶段，赖在显存里不走的推理权重副本（25.1 GiB 与 32.9 GiB）依然把训练峰值推上 91.4 GiB 与 81.8 GiB，双双撞穿 H100 80 GiB 物理墙。唯有升级到 **Sleep L2（释放权重物理页）**，才把 27B 八卡训练峰值压到 66.8 GiB、70B 三十二卡压到 49.4 GiB，既杜绝训练 OOM，又在推理阶段把 4k 并发度拉满到 101 条与 137 条序列。即便是原本不 OOM 的 Qwen3-8B，切换 Sleep L2 后 4k 并发序列数也从 80 条提升到 107 条（+33.8%），直接推高 Rollout 批处理效率。

### 4.2 场景二：Sleep Mode L2 与 FSDP 卸载切换耗时账本

```text
=== 场景 2：Sleep Mode L2 + FSDP 卸载切换耗时账（PCIe Gen5 有效 42 GB/s） ===
模型                  卡数      单卡搬运GiB    PCIe耗时      恢复耗时      总切换     2K占比     8K占比
------------------------------------------------------------------------------------
Qwen3-8B             8        38.1G     0.97s     0.25s    1.22s     5.3%     1.6%
Qwen3.8-27B         16        62.9G     1.61s     0.25s    1.86s     5.2%     1.5%
Qwen3.5-35B-A3B     16        81.5G     2.08s     0.25s    2.33s     8.2%     2.6%
Llama-3-70B         64        49.3G     1.26s     0.25s    1.51s     3.1%     0.9%
```

![8k 长序列下 Sleep L2 双向切换开销被摊薄至 2.6% 以内](assets/09-colocate-disagg/fig-03.svg)

这张表用数据回击了对「卸载太慢、PCIe 拖后腿」的过度担忧。看最后一行：64 张 H100 跑 Llama-3-70B 时，由于 ZeRO-3 把 70B 优化器状态平摊到 64 张卡，单卡每步往返搬运总量不过 49.3 GiB，在 PCIe Gen5 下仅花 1.26 秒，加上 0.25 秒元数据恢复合计 1.51 秒，在 8k 长推理步中占比仅有 **0.9%**！唯一需要留神的是第三行 Qwen3.5-35B-A3B：因为 MoE 模型总参数大（35B，决定卸载量 81.5 GiB）而激活计算快（3B，单步时间短），在 2k 短序列下卸载切换占比升至 8.2%；不过一旦进入 8k 长推理，占比同样回落到 2.6% 的健康区间。

### 4.3 场景三：64 卡分离池 Rollout 与 Train 配比扫描

```text
=== 场景 3：64 卡分离池 Rollout:Train 配比扫描（理论最优 r* = 75.0% = 48:16） ===
Rollout:Train   Rollout(s)   Train(s) 瓶颈侧               异步步时(s)      集群利用率  tok/s/GPU
--------------------------------------------------------------------------------------
16:48                150.0       16.7 Rollout受限           152.0      32.9%       1725
24:40                100.0       20.0 Rollout受限           102.0      49.0%       2570
32:32                 75.0       25.0 Rollout受限            77.0      64.9%       3404
40:24                 60.0       33.3 Rollout受限            62.0      80.6%       4228
48:16                 50.0       50.0 完美均衡                 52.0      96.2%       5041
52:12                 46.2       66.7 Train受限              68.7      72.8%       3818
56:8                  42.9      100.0 Train受限             102.0      49.0%       2570
```

![64 卡分离池在 48:16 达 96.2% 利用率，任一侧偏移皆饿死](assets/09-colocate-disagg/fig-04.svg)

观察表格两侧极其陡峭的 V 形谷底：当工程团队凭直觉按「对半开 32:32」分配卡池时，生成池要跑 75.0 秒而训练池 25.0 秒就完工干等，集群整体利用率直接掉到 64.9%，白白浪费了 22 张 H100 的算力；反过来，从最优的 48:16 仅仅多挪走 8 张训练卡变成 56:8，训练侧耗时就因为分母砍半从 50.0 秒暴涨到 100.0 秒，把集群利用率瞬间腰斩到 49.0%！更棘手的是，在实际长周期 RL 训练中，模型前期平均回复长度可能只有 1.5k（此时 $`r^* \approx 55\%`$），训到中期涌现出深度思考后长度涨到 8k（此时 $`r^* \approx 80\%`$）。如果分离池配比写死不动，前半程必然 Train 饿死、后半程必然 Rollout 饿死——这正是大型生产集群需要定期重测耗时比并支持**检查点热重构卡池配比**或引入**动态弹性角色切换卡**（Elastic Hybrid Workers）的根本原因。

### 4.4 场景四：8 卡到 512 卡每百万有效 Token 成本交叉账本

```text
=== 场景 4：共置 vs 同步分离 vs 异步分离每百万有效 Token 成本（H100 @ $2.80/hr） ===
    规模 长度偏斜                      共置($/1M)      同步分离($/1M)      异步分离($/1M) 胜出方案        
--------------------------------------------------------------------------------------
     8 低偏斜 (P99/P50=1.5x)     $    0.1812 $        0.3569 $        0.1997 共置胜出        
     8 高偏斜 (P99/P50=4.0x)     $    0.2461 $        0.4459 $        0.2124 异步分离胜出      
    32 低偏斜 (P99/P50=1.5x)     $    0.1896 $        0.3346 $        0.1766 异步分离胜出      
    32 高偏斜 (P99/P50=4.0x)     $    0.2575 $        0.4180 $        0.1879 异步分离胜出      
    64 低偏斜 (P99/P50=1.5x)     $    0.1938 $        0.3346 $        0.1694 异步分离胜出      
    64 高偏斜 (P99/P50=4.0x)     $    0.2632 $        0.4180 $        0.1801 异步分离胜出      
   256 低偏斜 (P99/P50=1.5x)     $    0.2022 $        0.3346 $        0.1741 异步分离胜出      
   256 高偏斜 (P99/P50=4.0x)     $    0.2746 $        0.4180 $        0.1851 异步分离胜出      
   512 低偏斜 (P99/P50=1.5x)     $    0.2064 $        0.3346 $        0.1765 异步分离胜出      
   512 高偏斜 (P99/P50=4.0x)     $    0.2803 $        0.4180 $        0.1877 异步分离胜出
```

![高偏斜与 32 卡以上规模是异步分离反超共置的成本拐点](assets/09-colocate-disagg/fig-05.svg)

结合四象限决策图，可以把全篇架构选型浓缩成一张可直接拿去评审的工程决策矩阵：

![按集群规模与序列长度偏斜选择共置、混部或异步分离](assets/09-colocate-disagg/fig-06.svg)

1. **8 到 16 卡小集群 + 常规低偏斜任务**：首选 **Sleep L2 全共置（verl HybridEngine）**。成本压到 $0.1812 每百万 Token，全同策略 0 滞后，算法调参最省心，免去拆池粒度折损。
2. **8 到 16 卡小集群 + 高偏斜长推理**：如果算法能接受 1 步滞后且拆池（如 6:2）能满足模型最小 TP 要求，可上异步分离（$0.2124）；若 27B/70B 最小训练并行就占满 8 卡无法拆分，则坚守 Sleep L2 共置并配合超长截断与分桶均衡。
3. **32 到 512 卡中大规模 + 高偏斜长思维链与 Agentic RL**：毫不犹豫选择 **有界异步分离（slime / AReaL 范式）**。在 512 卡规模下，单这一项架构决策就能把每百万 Token 成本从 $0.2803 砍到 $0.1877（省钱 33%），折合一台 512 卡 H100 集群连续训一个月可节省超过 30 万美元算力账单。
4. **任何规模都严禁部署纯同步分离**：无论 8 卡还是 512 卡，同步分离都稳居成本最高位（$0.33 到 $0.45），如果业务因为合规或算法复现需求死守 0 滞后，直接切回 Sleep L2 共置永远比同步分离便宜一倍。

## 第 5 章 生产排障、PCIe 争用与弹性配比调优手册

| 异常现象 | 核心观测信号 | 根因定位 | 工程处置与调参 |
|---|---|---|---|
| 共置训练第一步反向传播 OOM，但静态账显示余量充足 | `nvidia-smi` 显示训练态显存远超预期，推理权重未归零 | 仅开启了 Sleep L1（只清 KV）未开启 Sleep L2，或使用了不支持 `CuMemAllocator` 的旧版 PyTorch 分配器 | 确认升级到支持 `CuMemAllocator` 的 vLLM/SGLang 版本并设 `sleep(level=2)`；检查是否残留独立的 Reference 模型未卸载 |
| 切换阶段 PCIe 耗时比理论慢 3 倍，单步抖动超 8 秒 | `nsys` 显示 D2H/H2D 吞吐仅 12 GB/s，伴随高系统态 CPU 占用 | 卸载内存未分配为 Pinned Memory，或 8 卡进程未按 PCIe Root Complex 绑定 NUMA 节点，且未保地址导致反复重录 CUDA Graph | 强制 FSDP Offload 使用锁页内存池；用 `numactl` 按 GPU 亲和性绑核；核查日志确认 `wake_up` 阶段未触发 `Capturing CUDA graphs` |
| 共置任务在第一次 Rollout 前宿主机直接被杀（Exit Code 137） | `dmesg` 报 `Out of memory: Killed process`，GPU 显存正常 | 全机 8 卡同时把 FSDP 优化器状态换出至 Host RAM，总需 400+ GiB 击穿宿主机内存 | 核算单机主机内存至少达到单机总 FSDP 静态状态的 2.0 倍；若主机内存不足，改用更高卡数分摊 ZeRO-3 分片或仅卸载优化器 |
| 分离集群训到第 500 步后整体吞吐悄然下滑 30% | 生成池队列长期见底、训练池每步等待 20 秒以上，回复均长翻倍 | 模型涌现长思维链后 $`C_{\text{gen}}`$ 占比从 60% 涨到 82%，原有固定卡池配比失效 | 建立 $`r^* = C_{\text{gen}}/(C_{\text{gen}}+C_{\text{train}})`$ 自动追踪看板；每 200 步按最新耗时比在检查点重分配卡池，或启用可切换角色的弹性 Worker |
| 推理池唤醒后偶发 `CUDA illegal memory access` 崩溃 | 错误发生在恢复后首次 Decode 采样，开启同步调试指向 KV 块读写 | Sleep 前存在未同步的异步拷贝或投机采样草稿缓冲未纳入 `CuMemAllocator` 池管理 | 休眠前强插 `torch.cuda.synchronize()` 并排空所有推理请求队列；确保所有持久化推理张量均在自定义分配器上下文中分配 |

### 5.2 两套典型集群硬件资源核销表（8 卡 27B 与 64 卡 70B）

为了方便一线团队在采购或申请集群配额时直接对照签字，下表基于 [`../common/rl_specs.py`](../common/rl_specs.py) 汇总了两套最具代表性生产配置的端到端资源核销清单：

| 核销维度 | 方案 A：Qwen3.8-27B（8x H100 全共置） | 方案 B：Llama-3-70B（64x H100 异步分离） |
|---|---|---|
| 推荐部署拓扑 | verl 全共置 + Sleep L2 + 两段式唤醒 | slime 有界异步分离（48 卡 Rollout + 16 卡 Train，`max_staleness=1`） |
| 推理并行与单卡权重 | 4 副本 TP2，单卡 BF16 权重 25.1 GiB | 12 副本 TP4，单卡 BF16 权重 32.9 GiB |
| 训练并行与单卡静态显存 | 8 卡 FSDP ZeRO-3，单卡 50.3 GiB（推理期全卸载） | 16 卡训练池 TP4 + ZeRO-3（DP4），单卡静态 65.8 GiB（或扩至 32 卡训练池） |
| 单卡 HBM 峰值与余量 | 训练态 66.8 GiB（余 13.2 GiB）；推理态 KV 池 50.9 GiB | 推理卡独占 43.1 GiB KV 池（137 条 4k 并发）；训练卡独占算力免卸载 |
| 单机物理 Host RAM 下限 | 至少 1 TiB（8 卡 FSDP 静态合计 402 GiB × 2 倍安全余量） | 512 GiB 即可（分离部署无需全量参数反复进出 CPU 内存） |
| 关键互联与切换指标 | PCIe Gen5 绑定 NUMA 有效 42 GB/s，8 卡单步切换约 3.14 秒（16 卡降至 1.86 秒） | 400G InfiniBand 多轨树形广播 70B 权重（131.5 GiB），纯同步约 0.96 秒（含栅栏与排空约 1.1 至 1.5 秒，详算见第 10 章） |
| 配套 CPU 沙箱验证池 | 1 到 2 台 64 核 CPU 节点（接住 8 卡代码或数学验证流） | 6 到 8 台 64 核 CPU 节点（接住 48 卡连续长尾代码验证流） |

核销表再次凸显了一个容易漏算的隐性成本：**共置模式省的是 GPU 卡数，但极度依赖单机大容量 Host RAM（1 TiB 起步）与满血 PCIe Gen5 拓扑**；而异步分离模式在 64 卡以上规模虽然需要精细维护卡池配比与跨机网络，却彻底摆脱了单机 CPU 内存容量与 PCIe 带宽瓶颈，使每张 GPU 都能在自己最擅长的访存或算力象限内持续满载运行。在云上或自建机房做年度算力采购评审时，不能只看单张 GPU 的 TFLOPS 与 HBM 容量，必须同步核验单机 Host RAM 配比、PCIe 代际拓扑（是否直连 CPU 还是经过多级 PCIe Switch 争用）以及跨机网卡的 RDMA 轨数，否则账面上的共置省钱方案会在真实机房里因主机内存不足或 PCIe 带宽腰斩而彻底失灵，最终迫使团队在上线前临时追加主机硬件改造预算。

## 第 6 章 上线核对清单、代码练习与自测题

### 6.1 上线核对清单

- [ ] **Sleep L2 真机验证**：通过 `nvidia-smi` 实测确认：Rollout 结束进入 `sleep(level=2)` 后推理进程显存占用跌至 1 GiB 以内；`wake_up` 耗时低于 1 秒且日志无重新录制 CUDA Graph 输出。
- [ ] **主机内存与 NUMA 核对**：单机物理 RAM 容量大于等于全机 FSDP 静态状态的 2 倍（如 27B 八卡机配 1 TiB RAM），8 卡卸载线程已按 PCIe 亲和性绑定对应 NUMA 节点，实测单卡双向带宽不低于 35 GB/s。
- [ ] **最优卡池配比公式化**：分离部署上线前先用小样本压测单步 $`C_{\text{gen}}`$ 与 $`C_{\text{train}}`$，按 $`r^* = C_{\text{gen}} / (C_{\text{gen}} + C_{\text{train}})`$ 圆整至并行粒度整数倍，确保两池单步耗时偏差小于 15%。
- [ ] **长度漂移再平衡机制**：在看板监控 `T_rollout / T_train` 实时比值，当长思维链涌现导致任一侧持续空闲超过 20% 时触发检查点重配比。
- [ ] **规避同步分离反模式**：代码评审明确禁止「独立卡池 + 严格同步屏障」配置，在 0 滞后要求下默认使用 Sleep L2 全共置，在大集群高偏斜场景下默认使用 1 步有界异步分离。

### 6.2 配套代码练习

1. 修改 [`../09-colocate-disagg/sim_placement.py`](../09-colocate-disagg/sim_placement.py) 中 `compute_colocate_memory` 的 `gpu_key` 为 `h200-141g` 和 `b200-180g`，核对在 141 GiB 与 180 GiB 大显存卡上，Qwen3.8-27B 8 卡场景下 Sleep L1 是否不再 OOM，以及 Sleep L2 相比 L1 能多释放多少条 4k 并发序列。
2. 在 `simulate_pool_ratio_sweep` 中模拟长思维链涌现后的中后期负载（将 `rollout_gpu_s` 从 2,400 升至 4,800，保持 `train_gpu_s = 800`），求出新的理论最优配比 $`r^*`$，并计算若仍停留在旧的 48:16 配比会损失多少集群利用率。
3. 在 `simulate_cost_crossover` 中将 `gpu_key` 改为 `rtx-pro-6000`（96 GiB、$1.40 每小时）与 `b200-180g`（180 GiB、$5.20 每小时），比较不同硬件单价下共置与异步分离的成本交叉点是否发生位移。

### 6.3 自测题

1. 为什么在 8 卡 H100 上共置 Qwen3.8-27B 时，仅仅销毁 KV Cache 的 Sleep L1 依然会在训练阶段 OOM，而 Sleep L2 却可以把峰值显存从 91.4 GiB 压到 66.8 GiB？
2. `CuMemAllocator` 通过把虚拟地址保留与物理显存页映射解耦，具体规避了哪一项耗时最大的唤醒惩罚？为什么 Sleep L2 甚至不需要把推理权重备份到 CPU 内存？
3. 在一个 64 卡分离集群中，如果模型从训练初期的短回复（2k）演化到中期的长推理（8k），而运维团队一直维持初始的 32:32 固定卡池，集群会出现什么可观测的排队现象？应当如何动态修正？

---

[目录](./README.md) ｜ [上一章](./08-hybrid-engine-arch.md) ｜ [下一章](./10-weight-sync.md) ｜ [在 Colab 打开](https://colab.research.google.com/github/zyaochen/zero-to-rl/blob/main/colab/09-colocate-disagg.ipynb)
