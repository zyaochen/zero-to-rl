#!/usr/bin/env python3
"""End-to-end RL cluster capacity, GPU split, hardware comparison, and TCO simulator.

Uses shared model, GPU, and AdamW state baselines from common/rl_specs.py.

Covers:
  1. ladder: 8 -> 32 -> 128 -> 512 GPU scaling ladder across Qwen3-8B, Qwen3.8-27B,
             Qwen3.5-35B-A3B, Llama-3-70B, and DeepSeek-V3-671B.
  2. split: Disaggregated Rollout vs Trainer GPU allocation sweep vs colocated HybridEngine.
  3. hardware: Llama-3-70B 1,000-step GRPO cost across RTX PRO 6000 / H100 / H200 / B200.
  4. tco: Production 512-GPU reasoning RL campaign full TCO & rollback instability tax.

Pure Python 3.10+ standard library.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.rl_specs import (
    GIB,
    GPUS,
    MODELS,
    GpuSpec,
    ModelSpec,
    adamw_state_bytes_per_param,
)


def _estimate_step_breakdown(
    model: ModelSpec,
    gpu: GpuSpec,
    total_gpus: int,
    prompts_per_step: int,
    group_size: int,
    prompt_len: int,
    resp_len: int,
    rollout_ratio: float = 1.0,
    colocated: bool = True,
    train_mfu: float = 0.38,
    bw_eff: float = 0.65,
    ppo_epochs: int = 1,
    pcie_eff_gb_s: float = 42.0,
) -> tuple[float, float, float, float, float]:
    """Return (rollout_s, train_s, sync_s, step_wall_s, tail_idle_s) for one GRPO RL step.

    Colocated HybridEngine pays:
      1. Global synchronous rollout tail barrier across all replicas before train switch
         (tail_mult = 1.28, vs 1.10 under continuous disaggregated rollout streaming).
      2. Sleep L2 / FSDP offload-reload over PCIe Gen5 (aligned with Ch09:
         2 * FSDP_shard + 0.5 * rollout_weight_shard) plus NVLink weight reshard.
    Cross-node TP (> 8 GPUs on 8-GPU NVLink nodes) pays a 1.45x IB collective penalty.
    """
    trajs = prompts_per_step * group_size
    total_tokens = trajs * (prompt_len + resp_len)

    if colocated:
        rollout_gpus = total_gpus
        train_gpus = total_gpus
        tail_mult = 1.28
    else:
        rollout_gpus = max(1, round(total_gpus * rollout_ratio))
        train_gpus = max(1, total_gpus - rollout_gpus)
        tail_mult = 1.10

    # Search feasible TP degrees (1, 2, 4, 8, 16) and pick the one minimizing rollout_s
    weight_gib = model.weight_gib(2.0)
    kv_per_seq_gib = (prompt_len + resp_len) * model.kv_bytes_per_token(2.0) / GIB
    active_w_gb = model.active_weight_gb(2.0)
    best_rollout_s = float("inf")
    best_useful_rollout_s = float("inf")
    best_tp = 1

    for tp in (1, 2, 4, 8, 16):
        if tp > rollout_gpus:
            continue
        if weight_gib / tp > gpu.hbm_gib * 0.65:
            continue
        replicas = max(1, rollout_gpus // tp)
        trajs_per_replica = math.ceil(trajs / replicas)
        avail_kv_gib = max(2.0, tp * gpu.hbm_gib * 0.72 - weight_gib)
        max_conc = max(1, min(trajs_per_replica, int(avail_kv_gib / max(1e-6, kv_per_seq_gib))))
        waves = math.ceil(trajs_per_replica / max_conc)

        mean_kv_gb = max_conc * (prompt_len + 0.5 * resp_len) * model.kv_bytes_per_token(2.0) / 1e9
        cross_node_penalty = 1.45 if tp > 8 else 1.0
        tp_comm_factor = (1.0 + 0.08 * math.log2(tp)) * cross_node_penalty
        replica_bw_gb_s = tp * gpu.hbm_bw_tb_s * 1e3 * bw_eff
        decode_step_s = (active_w_gb + mean_kv_gb) / replica_bw_gb_s * tp_comm_factor
        prefill_s = (
            (trajs_per_replica * prompt_len * model.prefill_flops_per_token())
            / (tp * gpu.bf16_tflops * 0.45 * 1e12)
        )
        useful_s = prefill_s + waves * resp_len * decode_step_s
        cand_rollout_s = prefill_s + waves * resp_len * decode_step_s * tail_mult
        if cand_rollout_s < best_rollout_s:
            best_rollout_s = cand_rollout_s
            best_useful_rollout_s = useful_s
            best_tp = tp

    rollout_s = best_rollout_s
    tail_idle_s = rollout_s - best_useful_rollout_s

    # Training phase: Ref forward (2*N) + Actor forward/backward with recompute (8*N)
    ref_flops = total_tokens * model.prefill_flops_per_token()
    actor_flops = total_tokens * model.training_flops_per_token(checkpointing=True) * ppo_epochs
    cluster_tflops = train_gpus * gpu.bf16_tflops * train_mfu
    train_s = (ref_flops + actor_flops) / (cluster_tflops * 1e12)

    # Weight sync & mode switch
    if colocated:
        reshard_s = (model.params_b * 2.0) / max(1.0, gpu.nvlink_bw_gb_s * 0.45) + 0.6
        fsdp_shard_gib = model.params_b * 1e9 * adamw_state_bytes_per_param(3, total_gpus) / GIB
        rollout_shard_gib = weight_gib / best_tp
        offload_xfer_gib = 2.0 * fsdp_shard_gib + 0.5 * rollout_shard_gib
        eff_pcie = pcie_eff_gb_s if gpu.nvlink_bw_gb_s >= 400.0 else 28.0
        offload_s = (offload_xfer_gib * 1.07374) / eff_pcie + 0.25
        sync_s = reshard_s + offload_s
        step_wall_s = rollout_s + train_s + sync_s
    else:
        sync_bw_gb_s = gpu.ib_bw_gb_s * 0.65
        sync_s = (model.params_b * 2.0) / max(1.0, sync_bw_gb_s) + 1.8
        # Disaggregated overlaps rollout and training with pipeline sync barrier
        step_wall_s = max(rollout_s, train_s) + sync_s

    return rollout_s, train_s, sync_s, step_wall_s, tail_idle_s


def estimate_step_times(
    model: ModelSpec,
    gpu: GpuSpec,
    total_gpus: int,
    prompts_per_step: int,
    group_size: int,
    prompt_len: int,
    resp_len: int,
    rollout_ratio: float = 1.0,
    colocated: bool = True,
    train_mfu: float = 0.38,
    bw_eff: float = 0.65,
    ppo_epochs: int = 1,
) -> tuple[float, float, float, float]:
    """Return (rollout_s, train_s, sync_s, step_wall_s) for one GRPO RL step."""
    r_s, t_s, s_s, wall_s, _ = _estimate_step_breakdown(
        model,
        gpu,
        total_gpus,
        prompts_per_step,
        group_size,
        prompt_len,
        resp_len,
        rollout_ratio=rollout_ratio,
        colocated=colocated,
        train_mfu=train_mfu,
        bw_eff=bw_eff,
        ppo_epochs=ppo_epochs,
    )
    return r_s, t_s, s_s, wall_s


@dataclass(frozen=True)
class ScalingLadderRow:
    tier: str
    model_name: str
    gpu_name: str
    gpus: int
    prompts_x_g: str
    rollout_s: float
    train_s: float
    sync_s: float
    step_s: float
    eff_tok_s: int
    run_1k_hours: float
    run_1k_usd: float


def simulate_scaling_ladder() -> list[ScalingLadderRow]:
    """Scale from 8-GPU Qwen3-8B lab run to 512-GPU DeepSeek-V3-671B production run."""
    tiers = [
        ("Lab 8-GPU", "qwen3-8b", "h100-80g", 8, 32, 8, 512, 2048),
        ("Mid 32-GPU Dense", "qwen3.8-27b", "h100-80g", 32, 64, 8, 512, 4096),
        ("Mid 32-GPU MoE", "qwen3.5-35b-a3b", "h100-80g", 32, 64, 8, 512, 4096),
        ("Prod 128-GPU", "llama3-70b", "h200-141g", 128, 128, 8, 1024, 4096),
        ("Frontier 512-GPU", "deepseek-v3-671b", "h200-141g", 512, 256, 8, 1024, 8192),
    ]
    rows: list[ScalingLadderRow] = []
    for tier, mkey, gkey, n_gpu, p_cnt, g_sz, p_len, r_len in tiers:
        m = MODELS[mkey]
        g = GPUS[gkey]
        r_s, t_s, s_s, wall_s = estimate_step_times(
            m, g, n_gpu, p_cnt, g_sz, p_len, r_len, colocated=True
        )
        gen_tok = p_cnt * g_sz * r_len
        eff_tps = round(gen_tok / wall_s)
        hours_1k = (wall_s * 1000.0) / 3600.0
        usd_1k = hours_1k * n_gpu * g.hourly_usd
        rows.append(
            ScalingLadderRow(
                tier=tier,
                model_name=m.name,
                gpu_name=g.name,
                gpus=n_gpu,
                prompts_x_g=f"{p_cnt}x{g_sz}",
                rollout_s=round(r_s, 1),
                train_s=round(t_s, 1),
                sync_s=round(s_s, 1),
                step_s=round(wall_s, 1),
                eff_tok_s=eff_tps,
                run_1k_hours=round(hours_1k, 1),
                run_1k_usd=round(usd_1k, 0),
            )
        )
    return rows


@dataclass(frozen=True)
class SplitSweepRow:
    mode: str
    rollout_gpus: int
    train_gpus: int
    rollout_s: float
    train_s: float
    sync_s: float
    step_s: float
    bubble_pct: float
    steps_per_hr: float


def simulate_gpu_split_sweep(
    model_key: str = "llama3-70b",
    gpu_key: str = "h200-141g",
    total_gpus: int = 128,
) -> list[SplitSweepRow]:
    """Compare colocated HybridEngine vs disaggregated rollout/trainer GPU ratios."""
    m = MODELS[model_key]
    g = GPUS[gpu_key]
    rows: list[SplitSweepRow] = []

    # Colocated baseline: bubble includes both FSDP offload/sleep-wake switch AND
    # synchronous rollout wave tail barrier across all replicas.
    r_c, t_c, s_c, w_c, tail_c = _estimate_step_breakdown(
        m, g, total_gpus, 128, 8, 1024, 4096, colocated=True
    )
    coloc_bubble = (tail_c + s_c) / w_c * 100.0
    rows.append(
        SplitSweepRow(
            mode="Colocated HybridEngine",
            rollout_gpus=total_gpus,
            train_gpus=total_gpus,
            rollout_s=round(r_c, 1),
            train_s=round(t_c, 1),
            sync_s=round(s_c, 1),
            step_s=round(w_c, 1),
            bubble_pct=round(coloc_bubble, 2),
            steps_per_hr=round(3600.0 / w_c, 2),
        )
    )

    for ratio in (0.25, 0.375, 0.50, 0.625, 0.875):
        r_g = round(total_gpus * ratio)
        t_g = total_gpus - r_g
        r_s, t_s, s_s, w_s, tail_s = _estimate_step_breakdown(
            m, g, total_gpus, 128, 8, 1024, 4096, rollout_ratio=ratio, colocated=False
        )
        # Disaggregated idle bubble = unused GPU-seconds across faster side + rollout tail + sync
        used_gpu_s = r_g * (r_s - tail_s) + t_g * t_s
        total_gpu_s = total_gpus * w_s
        bubble = max(0.0, (1.0 - used_gpu_s / total_gpu_s) * 100.0)
        rows.append(
            SplitSweepRow(
                mode=f"Disagg {int(ratio * 100)}% Rollout",
                rollout_gpus=r_g,
                train_gpus=t_g,
                rollout_s=round(r_s, 1),
                train_s=round(t_s, 1),
                sync_s=round(s_s, 1),
                step_s=round(w_s, 1),
                bubble_pct=round(bubble, 2),
                steps_per_hr=round(3600.0 / w_s, 2),
            )
        )
    return rows


@dataclass(frozen=True)
class HardwareCompareRow:
    gpu_name: str
    min_gpus_zero3: int
    gpus_used: int
    step_s: float
    run_1k_hours: float
    gpu_hours: float
    usd_per_m_gen_tok: float
    total_run_usd: float


def simulate_hardware_comparison(
    model_key: str = "llama3-70b",
    steps: int = 1000,
    prompts: int = 128,
    group_size: int = 8,
    prompt_len: int = 1024,
    resp_len: int = 4096,
) -> list[HardwareCompareRow]:
    """Compare 1,000-step Llama-3-70B GRPO economics across 4 GPU SKUs."""
    m = MODELS[model_key]
    total_gen_m_tok = steps * prompts * group_size * resp_len / 1e6
    rows: list[HardwareCompareRow] = []

    for gkey, gpus_used in (
        ("rtx-pro-6000", 128),
        ("h100-80g", 128),
        ("h200-141g", 128),
        ("b200-180g", 64),
    ):
        g = GPUS[gkey]
        # Minimum GPUs for ZeRO-3 training (16 B/param static + ~25% activation/KV margin)
        min_g = 8
        while min_g < 512:
            per_gpu_gib = (
                m.params_b * 1e9 * adamw_state_bytes_per_param(3, min_g) / GIB
                + 18.0  # activations + ref buffer
            )
            if per_gpu_gib <= g.hbm_gib * 0.85:
                break
            min_g *= 2

        _, _, _, wall_s = estimate_step_times(
            m, g, gpus_used, prompts, group_size, prompt_len, resp_len, colocated=True
        )
        run_hrs = wall_s * steps / 3600.0
        gpu_hrs = run_hrs * gpus_used
        total_usd = gpu_hrs * g.hourly_usd
        usd_per_m = total_usd / total_gen_m_tok
        rows.append(
            HardwareCompareRow(
                gpu_name=g.name,
                min_gpus_zero3=min_g,
                gpus_used=gpus_used,
                step_s=round(wall_s, 1),
                run_1k_hours=round(run_hrs, 1),
                gpu_hours=round(gpu_hrs, 1),
                usd_per_m_gen_tok=round(usd_per_m, 2),
                total_run_usd=round(total_usd, 0),
            )
        )
    return rows


@dataclass(frozen=True)
class TcoBreakdownRow:
    regime: str
    gpu_compute_usd: float
    cpu_sandbox_usd: float
    storage_net_usd: float
    eval_cluster_usd: float
    instability_tax_usd: float
    total_campaign_usd: float
    usd_per_pct_pass1: float


def simulate_production_tco(
    base_gpu_hours: float = 128_000.0,
    gpu_key: str = "h200-141g",
    pass1_gain_pts: float = 14.0,
) -> list[TcoBreakdownRow]:
    """Full campaign TCO for a 512-GPU reasoning RL campaign under 3 stability regimes."""
    g = GPUS[gpu_key]
    base_gpu_usd = base_gpu_hours * g.hourly_usd
    # 512 GPUs running for 250 hours: 16 CPU sandbox nodes ($4.2/hr) + storage/ckpt + 32-GPU eval
    wall_hrs = base_gpu_hours / 512.0
    cpu_usd = 16 * 4.20 * wall_hrs
    # Sliding window of 5 full training checkpoints with FP32 AdamW states (~9.4-10.7 TB each)
    # plus 200 BF16 weight-only eval snapshots (~1.34 TB each) rotated to cold object store
    storage_usd = 14_500.0
    eval_usd = 32 * g.hourly_usd * (wall_hrs * 0.65)

    regimes = [
        ("Unstable (28% Rollback Tax)", 0.28),
        ("Standard Ops (12% Rollback Tax)", 0.12),
        ("Guarded Auto-Recovery (4% Tax)", 0.04),
    ]
    rows: list[TcoBreakdownRow] = []
    for name, tax_rate in regimes:
        tax_usd = (base_gpu_usd + cpu_usd) * tax_rate
        total = base_gpu_usd + cpu_usd + storage_usd + eval_usd + tax_usd
        rows.append(
            TcoBreakdownRow(
                regime=name,
                gpu_compute_usd=round(base_gpu_usd, 0),
                cpu_sandbox_usd=round(cpu_usd, 0),
                storage_net_usd=round(storage_usd, 0),
                eval_cluster_usd=round(eval_usd, 0),
                instability_tax_usd=round(tax_usd, 0),
                total_campaign_usd=round(total, 0),
                usd_per_pct_pass1=round(total / pass1_gain_pts, 0),
            )
        )
    return rows


def _print_ladder(rows: list[ScalingLadderRow]) -> None:
    print("\n=== Scenario 1: RL Cluster Scaling Ladder (8 -> 512 GPUs, 1,000 GRPO steps) ===")
    print(
        f"{'Tier':<18} {'Model':<17} {'GPU':<15} {'N':>4} {'Roll(s)':>8} "
        f"{'Trn(s)':>7} {'Sync':>6} {'Step(s)':>8} {'Tok/s':>8} {'1k Hrs':>7} {'1k USD':>9}"
    )
    for r in rows:
        print(
            f"{r.tier:<18} {r.model_name:<17} {r.gpu_name:<15} {r.gpus:>4d} "
            f"{r.rollout_s:>8.1f} {r.train_s:>7.1f} {r.sync_s:>6.1f} {r.step_s:>8.1f} "
            f"{r.eff_tok_s:>8d} {r.run_1k_hours:>7.1f} {r.run_1k_usd:>9.0f}"
        )


def _print_split(rows: list[SplitSweepRow]) -> None:
    print("\n=== Scenario 2: Colocated vs Disaggregated GPU Split (Llama-3-70B, 128xH200) ===")
    print(
        f"{'Mode':<24} {'R-GPU':>6} {'T-GPU':>6} {'Roll(s)':>8} {'Trn(s)':>8} "
        f"{'Sync':>6} {'Step(s)':>8} {'Bubble%':>8} {'Step/hr':>8}"
    )
    for r in rows:
        print(
            f"{r.mode:<24} {r.rollout_gpus:>6d} {r.train_gpus:>6d} {r.rollout_s:>8.1f} "
            f"{r.train_s:>8.1f} {r.sync_s:>6.1f} {r.step_s:>8.1f} "
            f"{r.bubble_pct:>7.2f}% {r.steps_per_hr:>8.2f}"
        )


def _print_hardware(rows: list[HardwareCompareRow]) -> None:
    print("\n=== Scenario 3: Hardware SKU Economics (Llama-3-70B, 1,000 steps, 4.19B gen tok) ===")
    print(
        f"{'GPU SKU':<19} {'MinZeRO3':>9} {'Used':>5} {'Step(s)':>8} "
        f"{'Hrs':>7} {'GPU-Hrs':>9} {'$/M tok':>8} {'Run USD':>9}"
    )
    for r in rows:
        print(
            f"{r.gpu_name:<19} {r.min_gpus_zero3:>9d} {r.gpus_used:>5d} {r.step_s:>8.1f} "
            f"{r.run_1k_hours:>7.1f} {r.gpu_hours:>9.1f} {r.usd_per_m_gen_tok:>8.2f} "
            f"{r.total_run_usd:>9.0f}"
        )


def _print_tco(rows: list[TcoBreakdownRow]) -> None:
    print("\n=== Scenario 4: 512xH200 Campaign Full TCO & Rollback Tax (+14pt Pass@1) ===")
    print(
        f"{'Stability Regime':<32} {'GPU$':>8} {'CPU$':>7} {'Stor$':>7} "
        f"{'Eval$':>7} {'Tax$':>8} {'Total$':>9} {'$/+1pt':>8}"
    )
    for r in rows:
        print(
            f"{r.regime:<32} {r.gpu_compute_usd:>8.0f} {r.cpu_sandbox_usd:>7.0f} "
            f"{r.storage_net_usd:>7.0f} {r.eval_cluster_usd:>7.0f} "
            f"{r.instability_tax_usd:>8.0f} {r.total_campaign_usd:>9.0f} "
            f"{r.usd_per_pct_pass1:>8.0f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL cluster capacity & TCO simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "ladder", "split", "hardware", "tco"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "ladder"):
        _print_ladder(simulate_scaling_ladder())
    if args.scenario in ("all", "split"):
        _print_split(simulate_gpu_split_sweep())
    if args.scenario in ("all", "hardware"):
        _print_hardware(simulate_hardware_comparison())
    if args.scenario in ("all", "tco"):
        _print_tco(simulate_production_tco())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
