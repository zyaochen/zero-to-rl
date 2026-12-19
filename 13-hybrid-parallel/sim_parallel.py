#!/usr/bin/env python3
"""FSDP2 vs Megatron 5D hybrid parallelism and Actor->Rollout resharding simulator for RL-13.

Models:
  1. Per-GPU Actor training memory ledger (weights, grads, FP32 AdamW, activations, PP inflight)
  2. FSDP2 (DTensor + TP + CP) vs Megatron (TP x PP x CP x EP x DP) step time & bubble
  3. Cross-layout Actor->Rollout resharding latency (TP mismatch, PP collapse, QKV/SwiGLU permute, EP remap)
  4. Large MoE 5D parallelism (DeepSeek-V3-671B on 256xH200)

Pure Python 3.10+ standard library; imports shared baselines from common/rl_specs.py.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.rl_specs import (
    GB,
    GIB,
    GPUS,
    MODELS,
    GpuSpec,
    ModelSpec,
    adamw_state_bytes_per_param,
)

NVLINK_EFF = 0.80
IB_EFF = 0.82
HBM_EFF = 0.75


@dataclass(frozen=True)
class ParallelConfig:
    """Training or inference parallel topology."""

    engine: str  # "fsdp2" | "megatron" | "vllm"
    world_size: int
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    vpp: int = 1  # Virtual pipeline stages per rank (Interleaved 1F1B; 1 = standard 1F1B)
    zero_stage: int = 3  # FSDP2 default=3; Megatron DistOpt ~ stage 1/2
    checkpointing: str = "full"  # "none" | "selective" | "full"

    @property
    def dp(self) -> int:
        denom = self.tp * self.pp * self.cp
        if self.world_size % denom != 0:
            raise ValueError(
                f"world_size {self.world_size} not divisible by tp*pp*cp={denom}"
            )
        return self.world_size // denom


@dataclass(frozen=True)
class TrainMemAndStep:
    """Memory breakdown (GiB) and training step efficiency metrics."""

    label: str
    engine: str
    layout: str
    static_gib: float
    act_gib: float
    total_gib: float
    fits_hbm: bool
    pp_bubble_pct: float
    comm_overhead_pct: float
    eff_mfu_pct: float
    train_step_s: float


@dataclass(frozen=True)
class ReshardResult:
    """Cross-layout weight remapping cost from Actor training to Rollout inference."""

    label: str
    train_layout: str
    infer_layout: str
    nvlink_gib: float
    ib_gib: float
    permute_ms: float
    t_reshard_s: float
    dominant_bottleneck: str


def analyze_train_parallel(
    model: ModelSpec,
    gpu: GpuSpec,
    cfg: ParallelConfig,
    *,
    seq_len: int = 16384,
    micro_batch: int = 1,
    global_batch_seqs: int = 256,
    label: str = "",
) -> TrainMemAndStep:
    """Compute per-GPU Actor memory footprint, PP bubble, communication overhead, and step time."""
    dp = cfg.dp
    if model.is_moe and cfg.ep > 1 and cfg.ep > cfg.world_size // cfg.pp:
        raise ValueError(f"EP={cfg.ep} exceeds ranks per PP stage")

    # --- 1. Static memory (weights + grads + FP32 AdamW states) ---
    # Non-expert params vs expert params split for MoE.
    if model.is_moe:
        # Approximate: ~92% of MoE params live in routed experts, ~8% shared/attn/embed.
        expert_frac = 0.92
        shared_params = model.params_b * 1e9 * (1.0 - expert_frac)
        expert_params = model.params_b * 1e9 * expert_frac
        # Expert weights shard across EP * PP; shared weights shard across TP * PP.
        dp_expert = max(1, (dp * cfg.tp * cfg.cp) // max(1, cfg.ep))
        shared_shard_params = shared_params / (cfg.tp * cfg.pp)
        expert_shard_params = expert_params / (cfg.ep * cfg.pp)
        shared_bpp = adamw_state_bytes_per_param(cfg.zero_stage, max(1, dp * cfg.cp))
        expert_bpp = adamw_state_bytes_per_param(cfg.zero_stage, dp_expert)
        static_bytes = shared_shard_params * shared_bpp + expert_shard_params * expert_bpp
    else:
        shard_params = (model.params_b * 1e9) / (cfg.tp * cfg.pp)
        bpp = adamw_state_bytes_per_param(cfg.zero_stage, max(1, dp * cfg.cp))
        static_bytes = shard_params * bpp

    # Add 2.5 GiB CUDA context / NCCL buffers overhead.
    static_gib = static_bytes / GIB + 2.5

    # --- 2. Dynamic activation memory ---
    # Standard Korthikanti/Megatron-SP formula per layer for BF16:
    #   full checkpointing: store layer input (2 * b * s * h) + small recompute working set
    #   selective: ~11 * b * s * h bytes/layer (saves QKV/MLP checkpoints, recomputes attention)
    #   none: ~34 * b * s * h + attention scores
    s_local = seq_len / cfg.cp
    layers_local = model.layers / cfg.pp
    if cfg.checkpointing == "full":
        bytes_per_layer = 2.0 * micro_batch * s_local * model.hidden_size / cfg.tp
        # Working memory for 1 active recomputed layer + logits (b * s_local * vocab * 4B FP32)
        work_bytes = (
            18.0 * micro_batch * s_local * model.hidden_size / cfg.tp
            + micro_batch * s_local * model.vocab_size * 4.0 / cfg.tp
        )
    elif cfg.checkpointing == "selective":
        bytes_per_layer = 11.0 * micro_batch * s_local * model.hidden_size / cfg.tp
        work_bytes = micro_batch * s_local * model.vocab_size * 4.0 / cfg.tp
    elif cfg.checkpointing == "none":
        bytes_per_layer = 34.0 * micro_batch * s_local * model.hidden_size / cfg.tp
        work_bytes = micro_batch * s_local * model.vocab_size * 4.0 / cfg.tp
    else:
        raise ValueError(f"unsupported checkpointing: {cfg.checkpointing}")

    # 1F1B pipeline holds up to `pp` microbatches of activations in flight on stage 0.
    pp_inflight = max(1, cfg.pp)
    act_bytes = layers_local * bytes_per_layer * pp_inflight + work_bytes
    act_gib = act_bytes / GIB
    total_gib = static_gib + act_gib
    fits = total_gib <= gpu.hbm_gib * 0.92

    # --- 3. Step time, PP bubble, and communication overhead ---
    if cfg.vpp < 1:
        raise ValueError("vpp must be >= 1")
    num_microbatches = max(1, global_batch_seqs // max(1, dp * micro_batch))
    # Interleaved 1F1B (VPP): bubble_time = (PP-1)/V, useful_time = M
    # -> bubble_fraction = (PP - 1) / (PP - 1 + V * M). Reduces to (PP - 1)/(PP - 1 + M) when V = 1.
    pp_bubble = (
        (cfg.pp - 1.0) / (cfg.pp - 1.0 + cfg.vpp * num_microbatches)
        if cfg.pp > 1
        else 0.0
    )

    # Communication overhead fraction (exposed after overlap):
    # - TP within 8-GPU NVLink node: ~3.5% for TP=4, ~6% for TP=8; >8 crosses IB (+18%)
    tp_oh = 0.0
    if cfg.tp > 1:
        tp_oh = 0.015 * (cfg.tp - 1) / cfg.tp * (1.0 if cfg.tp <= 8 else 4.0) * 3.5
    # - CP ring-attention overlap: small (~2%) at 16k when CP <= 4
    cp_oh = 0.02 * (cfg.cp - 1) / max(1, cfg.cp) if cfg.cp > 1 else 0.0
    # - FSDP2 ZeRO-3 AllGather + ReduceScatter exposed tail (~5% intra-node, ~10% multi-node)
    fsdp_oh = 0.0
    if cfg.engine == "fsdp2":
        fsdp_oh = 0.05 if dp <= 8 else 0.105
    elif cfg.zero_stage >= 1:
        fsdp_oh = 0.035 if dp <= 8 else 0.06
    # - MoE EP All-to-All dispatch/combine overhead
    ep_oh = 0.0
    if model.is_moe and cfg.ep > 1:
        ep_oh = 0.06 if cfg.ep <= 8 else 0.13

    comm_oh = min(0.45, tp_oh + cp_oh + fsdp_oh + ep_oh)
    base_mfu = 0.50 if cfg.checkpointing == "full" else 0.54
    eff_mfu = base_mfu * (1.0 - pp_bubble) * (1.0 - comm_oh)

    # Total Actor training FLOPs for global_batch_seqs (1 forward + backward pass:
    # 8 * N_active with full activation checkpointing, 6 * N_active otherwise).
    total_tokens = global_batch_seqs * seq_len
    flops_per_tok = model.training_flops_per_token(checkpointing=(cfg.checkpointing == "full"))
    total_flops = total_tokens * flops_per_tok
    cluster_flops_s = cfg.world_size * gpu.bf16_tflops * 1e12 * eff_mfu
    step_s = total_flops / cluster_flops_s

    layout = f"TP={cfg.tp},PP={cfg.pp},CP={cfg.cp},EP={cfg.ep},DP={dp}"
    return TrainMemAndStep(
        label=label or f"{cfg.engine}:{layout}",
        engine=cfg.engine,
        layout=layout,
        static_gib=static_gib,
        act_gib=act_gib,
        total_gib=total_gib,
        fits_hbm=fits,
        pp_bubble_pct=pp_bubble * 100.0,
        comm_overhead_pct=comm_oh * 100.0,
        eff_mfu_pct=eff_mfu * 100.0,
        train_step_s=step_s,
    )


def simulate_reshard(
    model: ModelSpec,
    gpu: GpuSpec,
    train_cfg: ParallelConfig,
    infer_cfg: ParallelConfig,
    *,
    dtype_bytes: float = 2.0,
    nics_per_node: int = 8,
    gpus_per_node: int = 8,
    label: str = "",
) -> ReshardResult:
    """Quantify Actor->Rollout weight remapping bytes and latency across layouts."""
    total_bytes = model.params_b * 1e9 * dtype_bytes
    dp_t = train_cfg.dp
    nv_bw = gpu.nvlink_bw_gb_s * NVLINK_EFF * GB
    ib_bw = gpu.ib_bw_gb_s * IB_EFF * GB
    hbm_bw = gpu.hbm_bw_tb_s * 1e12 * HBM_EFF

    # 1. FSDP2/ZeRO-3 unshard bytes inside training DP group
    nvlink_bytes = 0.0
    ib_bytes = 0.0
    if train_cfg.zero_stage == 3 and dp_t > 1:
        per_stage_bytes = total_bytes / (train_cfg.tp * train_cfg.pp)
        unshard_b = per_stage_bytes * (dp_t - 1) / dp_t
        if dp_t * train_cfg.tp <= gpus_per_node:
            nvlink_bytes += unshard_b
        else:
            ib_bytes += unshard_b

    # 2. TP mismatch resharding (split/concat + QKV/SwiGLU fused projection permute)
    tp_mismatch = train_cfg.tp != infer_cfg.tp
    if tp_mismatch:
        # Must gather across LCM/max TP slice and re-slice into infer_cfg.tp
        tp_move = total_bytes / train_cfg.pp * (1.0 - 1.0 / max(train_cfg.tp, infer_cfg.tp))
        if max(train_cfg.tp, infer_cfg.tp) <= gpus_per_node:
            nvlink_bytes += tp_move
        else:
            ib_bytes += tp_move

    # 3. PP collapse (PP_train > 1 -> PP_infer == 1): every rollout replica must fetch
    # (PP_train - 1) / PP_train of layers from remote pipeline stages over IB!
    pp_collapse = train_cfg.pp > infer_cfg.pp
    if pp_collapse:
        remote_frac = (train_cfg.pp - infer_cfg.pp) / train_cfg.pp
        # Per rollout node, all NICs (up to tp_infer) receive in parallel from remote PP stages.
        ib_bytes += total_bytes * remote_frac / min(infer_cfg.tp, nics_per_node)

    # 4. MoE Expert Parallelism (EP_train != EP_infer) redistribution
    ep_mismatch = model.is_moe and (train_cfg.ep != infer_cfg.ep)
    if ep_mismatch:
        expert_bytes = total_bytes * 0.92
        # Fraction of experts that must change owning GPU rank.
        move_frac = abs(train_cfg.ep - infer_cfg.ep) / max(train_cfg.ep, infer_cfg.ep)
        per_rank_ep_bytes = (expert_bytes / max(train_cfg.ep, infer_cfg.ep)) * move_frac
        if max(train_cfg.ep, infer_cfg.ep) <= gpus_per_node:
            nvlink_bytes += per_rank_ep_bytes
        else:
            ib_bytes += per_rank_ep_bytes

    # 5. Tensor layout permutation (QKV interleaved vs separate, SwiGLU Gate+Up merge)
    # Occurs whenever engine changes (Megatron -> vLLM/SGLang) or TP mismatches.
    needs_permute = (train_cfg.engine == "megatron") or tp_mismatch or ep_mismatch
    permute_bytes = (total_bytes / infer_cfg.tp) * (2.0 if needs_permute else 0.5)
    t_permute_s = permute_bytes / hbm_bw

    t_nv = nvlink_bytes / nv_bw
    t_ib = ib_bytes / ib_bw

    # Bucketed streaming overlaps NVLink/permute partially with IB; fixed sync barrier ~45ms.
    t_comm = max(t_ib, t_nv) + 0.25 * min(t_ib, t_nv)
    t_total = t_comm + t_permute_s + 0.045

    if t_ib >= max(t_nv, t_permute_s) and ib_bytes > 0:
        bottleneck = "IB跨机汇聚(PP/DP/EP)"
    elif t_nv >= t_permute_s and nvlink_bytes > 0:
        bottleneck = "NVLink机内重切(TP)"
    else:
        bottleneck = "HBM张量重排(QKV/MLP)"

    t_str = f"{train_cfg.engine}(TP{train_cfg.tp}/PP{train_cfg.pp}/CP{train_cfg.cp}/EP{train_cfg.ep})"
    i_str = f"vLLM(TP{infer_cfg.tp}/PP{infer_cfg.pp}/EP{infer_cfg.ep})"
    return ReshardResult(
        label=label or f"{t_str}->{i_str}",
        train_layout=t_str,
        infer_layout=i_str,
        nvlink_gib=nvlink_bytes / GIB,
        ib_gib=ib_bytes / GIB,
        permute_ms=t_permute_s * 1000.0,
        t_reshard_s=t_total,
        dominant_bottleneck=bottleneck,
    )


def scenario_mem_wall() -> list[TrainMemAndStep]:
    """Scenario 1: Per-GPU memory breakdown at S=16k showing OOM wall without CP/PP."""
    g_h100 = GPUS["h100-80g"]
    g_h200 = GPUS["h200-141g"]
    print("\n=== Scenario 1: Actor Training Memory Wall at Context S=16k (Full vs Selective Ckpt) ===")
    header = (
        f"{'Case':<34} {'Static':>8} {'Activ':>8} {'Total':>8} {'HBM':>6} {'Fit?':>5}"
    )
    print(header)
    print("-" * len(header))
    cases = [
        ("Qwen3.8-27B 8xH100 FSDP2(CP1,sel)", MODELS["qwen3.8-27b"], g_h100, ParallelConfig("fsdp2", 8, tp=1, cp=1, zero_stage=3, checkpointing="selective")),
        ("Qwen3.8-27B 8xH100 FSDP2(CP2,full)", MODELS["qwen3.8-27b"], g_h100, ParallelConfig("fsdp2", 8, tp=1, cp=2, zero_stage=3, checkpointing="full")),
        ("Llama-3-70B 64xH100 FSDP2(TP1,CP1)", MODELS["llama3-70b"], g_h100, ParallelConfig("fsdp2", 64, tp=1, cp=1, zero_stage=3, checkpointing="selective")),
        ("Llama-3-70B 64xH100 FSDP2(TP4,CP2)", MODELS["llama3-70b"], g_h100, ParallelConfig("fsdp2", 64, tp=4, cp=2, zero_stage=3, checkpointing="full")),
        ("Llama-3-70B 64xH100 Meg(TP4,PP2,CP2)", MODELS["llama3-70b"], g_h100, ParallelConfig("megatron", 64, tp=4, pp=2, cp=2, zero_stage=1, checkpointing="full")),
        ("DS-V3-671B 256xH200 Meg(TP4,PP4,EP8)", MODELS["deepseek-v3-671b"], g_h200, ParallelConfig("megatron", 256, tp=4, pp=4, cp=1, ep=8, zero_stage=1, checkpointing="full")),
    ]
    out: list[TrainMemAndStep] = []
    for lbl, m, g, cfg in cases:
        r = analyze_train_parallel(m, g, cfg, seq_len=16384, micro_batch=1, global_batch_seqs=256, label=lbl)
        out.append(r)
        print(
            f"{r.label:<34} {r.static_gib:>7.1f}G {r.act_gib:>7.1f}G {r.total_gib:>7.1f}G "
            f"{g.hbm_gib:>5.0f}G {'OK' if r.fits_hbm else 'OOM':>5}"
        )
    return out


def scenario_fsdp2_vs_megatron() -> list[tuple[TrainMemAndStep, ReshardResult]]:
    """Scenario 2: FSDP2 vs Megatron on 64xH100 Llama-3-70B (S=16k) + reshard to vLLM TP=8."""
    m = MODELS["llama3-70b"]
    g = GPUS["h100-80g"]
    infer_vllm = ParallelConfig("vllm", 64, tp=8, pp=1)
    configs = [
        ("FSDP2(TP=4,CP=2,DP=8)", ParallelConfig("fsdp2", 64, tp=4, pp=1, cp=2, zero_stage=3, checkpointing="full")),
        ("FSDP2(TP=8,CP=1,DP=8)", ParallelConfig("fsdp2", 64, tp=8, pp=1, cp=1, zero_stage=3, checkpointing="full")),
        ("Megatron(TP=4,PP=2,CP=2)", ParallelConfig("megatron", 64, tp=4, pp=2, cp=2, zero_stage=1, checkpointing="full")),
        ("Megatron(TP=8,PP=2,CP=1)", ParallelConfig("megatron", 64, tp=8, pp=2, cp=1, zero_stage=1, checkpointing="full")),
        ("Megatron(TP=4,PP=4,CP=1)", ParallelConfig("megatron", 64, tp=4, pp=4, cp=1, zero_stage=1, checkpointing="full")),
    ]
    print("\n=== Scenario 2: FSDP2 vs Megatron on 64xH100 (Llama-3-70B, S=16k -> vLLM TP=8) ===")
    header = (
        f"{'Config':<25} {'Mem(G)':>7} {'PPBub%':>7} {'Comm%':>6} {'MFU%':>6} "
        f"{'Step(s)':>8} {'Reshard':>8} {'Total(s)':>9}"
    )
    print(header)
    print("-" * len(header))
    pairs: list[tuple[TrainMemAndStep, ReshardResult]] = []
    for lbl, cfg in configs:
        tr = analyze_train_parallel(m, g, cfg, seq_len=16384, micro_batch=1, global_batch_seqs=256, label=lbl)
        rs = simulate_reshard(m, g, cfg, infer_vllm, label=lbl)
        pairs.append((tr, rs))
        print(
            f"{lbl:<25} {tr.total_gib:>6.1f}G {tr.pp_bubble_pct:>6.1f}% {tr.comm_overhead_pct:>5.1f}% "
            f"{tr.eff_mfu_pct:>5.1f}% {tr.train_step_s:>7.2f}s {rs.t_reshard_s:>7.2f}s "
            f"{tr.train_step_s + rs.t_reshard_s:>8.2f}s"
        )
    return pairs


def scenario_reshard_matrix() -> list[ReshardResult]:
    """Scenario 3: Six Train->Infer layout pairs showing NVLink vs IB reshard cost (Llama-3-70B)."""
    m = MODELS["llama3-70b"]
    g = GPUS["h100-80g"]
    print("\n=== Scenario 3: Train->Rollout Resharding Ledger (Llama-3-70B BF16, 64xH100) ===")
    header = (
        f"{'Case':<30} {'NVLink(G)':>10} {'IB(G)':>8} {'Perm(ms)':>9} {'Total(s)':>9} {'Bottleneck'}"
    )
    print(header)
    print("-" * (len(header) + 12))
    pairs = [
        ("Meg(TP8,PP1) -> vLLM(TP8)", ParallelConfig("megatron", 64, tp=8, pp=1, zero_stage=1), ParallelConfig("vllm", 64, tp=8, pp=1)),
        ("FSDP2(TP8,DP8) -> vLLM(TP8)", ParallelConfig("fsdp2", 64, tp=8, pp=1, zero_stage=3), ParallelConfig("vllm", 64, tp=8, pp=1)),
        ("Meg(TP4,PP1) -> vLLM(TP8)", ParallelConfig("megatron", 64, tp=4, pp=1, zero_stage=1), ParallelConfig("vllm", 64, tp=8, pp=1)),
        ("FSDP2(TP4,DP16) -> vLLM(TP8)", ParallelConfig("fsdp2", 64, tp=4, pp=1, zero_stage=3), ParallelConfig("vllm", 64, tp=8, pp=1)),
        ("Meg(TP4,PP2) -> vLLM(TP8)", ParallelConfig("megatron", 64, tp=4, pp=2, zero_stage=1), ParallelConfig("vllm", 64, tp=8, pp=1)),
        ("Meg(TP2,PP4) -> vLLM(TP4)", ParallelConfig("megatron", 64, tp=2, pp=4, zero_stage=1), ParallelConfig("vllm", 64, tp=4, pp=1)),
    ]
    out: list[ReshardResult] = []
    for lbl, t_cfg, i_cfg in pairs:
        r = simulate_reshard(m, g, t_cfg, i_cfg, label=lbl)
        out.append(r)
        print(
            f"{r.label:<30} {r.nvlink_gib:>9.1f}G {r.ib_gib:>7.1f}G "
            f"{r.permute_ms:>8.1f} {r.t_reshard_s:>8.3f}s {r.dominant_bottleneck}"
        )
    return out


def scenario_moe_5d() -> list[tuple[TrainMemAndStep, ReshardResult]]:
    """Scenario 4: DeepSeek-V3-671B 5D parallelism on 256xH200 (141G) with EP remapping."""
    m = MODELS["deepseek-v3-671b"]
    g = GPUS["h200-141g"]
    print("\n=== Scenario 4: DeepSeek-V3-671B 5D Parallelism & EP Reshard (256xH200 141G) ===")
    header = (
        f"{'Case':<34} {'Mem(G)':>7} {'Fit':>4} {'MFU%':>6} {'Step(s)':>8} {'Reshard(s)':>11}"
    )
    print(header)
    print("-" * len(header))
    cases = [
        ("Meg(TP4,PP4,EP8)->vLLM(TP8,EP8)", ParallelConfig("megatron", 256, tp=4, pp=4, cp=1, ep=8, zero_stage=1), ParallelConfig("vllm", 256, tp=8, pp=1, ep=8)),
        ("Meg(TP4,PP4,EP8)->vLLM(TP1,EP32)", ParallelConfig("megatron", 256, tp=4, pp=4, cp=1, ep=8, zero_stage=1), ParallelConfig("vllm", 256, tp=1, pp=1, ep=32)),
        ("Meg(TP2,PP8,EP16)->vLLM(TP1,EP32)", ParallelConfig("megatron", 256, tp=2, pp=8, cp=1, ep=16, zero_stage=1), ParallelConfig("vllm", 256, tp=1, pp=1, ep=32)),
        ("Meg(TP4,PP2,EP16)->vLLM(TP8,EP16)", ParallelConfig("megatron", 256, tp=4, pp=2, cp=1, ep=16, zero_stage=1), ParallelConfig("vllm", 256, tp=8, pp=1, ep=16)),
    ]
    out: list[tuple[TrainMemAndStep, ReshardResult]] = []
    for lbl, t_cfg, i_cfg in cases:
        tr = analyze_train_parallel(m, g, t_cfg, seq_len=16384, micro_batch=1, global_batch_seqs=512, label=lbl)
        rs = simulate_reshard(m, g, t_cfg, i_cfg, dtype_bytes=1.02, label=lbl)  # FP8 rollout weights
        out.append((tr, rs))
        print(
            f"{lbl:<34} {tr.total_gib:>6.1f}G {'OK' if tr.fits_hbm else 'OOM':>4} "
            f"{tr.eff_mfu_pct:>5.1f}% {tr.train_step_s:>7.2f}s {rs.t_reshard_s:>10.3f}s"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-13 FSDP2 & Megatron Hybrid Parallelism Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "mem_wall", "fsdp2_vs_megatron", "reshard_matrix", "moe_5d"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "mem_wall"):
        scenario_mem_wall()
    if args.scenario in ("all", "fsdp2_vs_megatron"):
        scenario_fsdp2_vs_megatron()
    if args.scenario in ("all", "reshard_matrix"):
        scenario_reshard_matrix()
    if args.scenario in ("all", "moe_5d"):
        scenario_moe_5d()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
