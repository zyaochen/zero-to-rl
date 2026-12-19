#!/usr/bin/env python3
"""RL training system architecture simulator: verl, OpenRLHF, and slime (RL-08).

Pure Python 3.9+ standard library. Uses shared model and GPU specs from
``common/rl_specs.py``.

Scenarios:
  step-profile     4-stage RL step wall-time breakdown (Rollout/Logprob/Verify/Train)
  topology         verl HybridEngine vs OpenRLHF Ray Actor vs slime Async Disagg
  async-staleness  Sync barrier vs bounded-staleness async pipeline throughput & ESS
  control-plane    Driver serialization vs SPMD worker-group control-plane scaling
  all              Run all four scenarios
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.rl_specs import GPUS, MODELS


@dataclass(frozen=True)
class StepProfileRow:
    """Four-stage step wall-time breakdown on a 64-GPU cluster."""

    model_name: str
    resp_len: int
    rollout_s: float
    logprob_s: float
    verify_s: float
    train_s: float
    sync_s: float
    total_s: float
    rollout_pct: float


@dataclass(frozen=True)
class TopologyRow:
    """Comparison of verl, OpenRLHF, and slime execution topologies on 64x H100."""

    framework: str
    placement: str
    step_time_s: float
    throughput_tok_s_gpu: float
    gpu_util_pct: float
    reshard_or_sync_s: float
    max_staleness: int


@dataclass(frozen=True)
class StalenessRow:
    """Throughput, bubble, and effective sample size across staleness bounds k."""

    staleness_k: int
    label: str
    step_time_s: float
    throughput_tok_s_gpu: float
    bubble_pct: float
    mean_lag: float
    rho_var: float
    ess_ratio: float


@dataclass(frozen=True)
class ControlPlaneRow:
    """Control-plane overhead scaling from 8 to 512 GPUs."""

    num_gpus: int
    driver_data_pass_s: float
    spmd_meta_rpc_s: float
    driver_mem_gib: float
    spmd_mem_gib: float
    speedup_x: float


def estimate_step_profile(
    model_key: str,
    gpu_key: str = "h100-80g",
    num_gpus: int = 64,
    batch_prompts: int = 512,
    group_size: int = 8,
    prompt_len: int = 1024,
    resp_len: int = 4096,
    tp_rollout: int = 1,
    verify_s: float = 1.8,
) -> StepProfileRow:
    """Estimate 4-stage synchronous RL step time on a homogeneous GPU cluster.

    - Rollout: HBM-bandwidth limited autoregressive decode across concurrent batch per replica.
      Each decode step reads active weights + KV cache for all active sequences in the replica,
      at realistic HBM bandwidth utilization 0.55. Tail skew factor 1.35 captures long sequences.
    - Ref + Old Logprob: forward-only prefill (2 * 2 * N_active * total_tokens) at MFU 0.48.
    - Actor Train: 1 PPO epoch with recompute (8 * N_active * total_tokens) at MFU 0.40.
    - Weight Sync: reshard / broadcast weights over NVLink + IB.
    """
    m = MODELS[model_key]
    g = GPUS[gpu_key]
    total_seqs = batch_prompts * group_size
    total_tokens = total_seqs * (prompt_len + resp_len)

    # Number of rollout replicas across num_gpus
    replicas = max(1, num_gpus // tp_rollout)
    seqs_per_replica = total_seqs / replicas
    # Active decode concurrency per replica bounded by KV cache & scheduling batch (cap 64)
    conc_batch = min(64.0, seqs_per_replica)
    waves = seqs_per_replica / conc_batch

    # Per decode step bytes per GPU: (active weights / tp) + (conc_batch * kv_avg / tp)
    avg_ctx = prompt_len + 0.5 * resp_len
    kv_bytes_gpu = (conc_batch * avg_ctx * m.kv_bytes_per_token(2.0)) / tp_rollout
    weight_bytes_gpu = (m.active_weight_gb(2.0) * 1e9) / tp_rollout
    eff_bw_bytes_s = g.hbm_bw_tb_s * 1e12 * 0.55
    step_decode_s = (weight_bytes_gpu + kv_bytes_gpu) / eff_bw_bytes_s
    # Apply 1.35x length-tail skew (longest response in wave dictates wave barrier)
    rollout_s = waves * resp_len * step_decode_s * 1.35

    # Forward-only Ref + Old Logprob (two forward passes over full sequence)
    logprob_flops = 2.0 * m.prefill_flops_per_token() * total_tokens
    logprob_s = logprob_flops / (num_gpus * g.bf16_tflops * 1e12 * 0.48)

    # Actor update (8*N_active with activation checkpointing)
    train_flops = m.training_flops_per_token(checkpointing=True) * total_tokens
    train_s = train_flops / (num_gpus * g.bf16_tflops * 1e12 * 0.40)

    # Weight reshard / sync over IB/NVLink (effective 60% of IB per rank for cross-node allgather)
    weight_gb = m.params_b * 2.0
    sync_s = 0.6 + weight_gb / (g.ib_bw_gb_s * 0.60)

    total_s = rollout_s + logprob_s + verify_s + train_s + sync_s
    return StepProfileRow(
        model_name=m.name,
        resp_len=resp_len,
        rollout_s=rollout_s,
        logprob_s=logprob_s,
        verify_s=verify_s,
        train_s=train_s,
        sync_s=sync_s,
        total_s=total_s,
        rollout_pct=100.0 * rollout_s / total_s,
    )


def simulate_step_profiles() -> list[StepProfileRow]:
    """Run step breakdown across models and response lengths on 64x H100."""
    configs = (
        ("qwen3-8b", 2048, 1),
        ("qwen3-8b", 8192, 1),
        ("qwen3-8b", 16384, 1),
        ("qwen3.8-27b", 4096, 2),
        ("qwen3.5-35b-a3b", 8192, 2),
        ("llama3-70b", 4096, 4),
    )
    return [
        estimate_step_profile(key, resp_len=rlen, tp_rollout=tp)
        for key, rlen, tp in configs
    ]


def simulate_topologies(
    model_key: str = "qwen3-8b",
    num_gpus: int = 64,
    resp_len: int = 16384,
) -> list[TopologyRow]:
    """Compare verl HybridEngine, OpenRLHF Disaggregated, and slime Async on 64x H100."""
    tp = 1 if model_key == "qwen3-8b" else 2
    base = estimate_step_profile(model_key, num_gpus=num_gpus, resp_len=resp_len, tp_rollout=tp)
    total_resp_tokens = 512 * 8 * resp_len

    # 1. verl HybridFlow (Colocate 64 GPUs: all 64 do rollout then all 64 do train; 3D-HybridEngine resharding)
    verl_reshard = 3.2
    verl_step = base.rollout_s + base.logprob_s + base.verify_s + base.train_s + verl_reshard
    verl_util = 100.0 * (base.rollout_s / 1.35 + base.logprob_s + base.train_s) / verl_step

    # 2. OpenRLHF Ray Actor Disaggregated (Sync 48 Rollout + 16 Train; wait barrier between pools)
    # 48 rollout GPUs -> rollout takes 64/48 = 1.333x; 16 train GPUs -> train+logprob takes 64/16 = 4x
    r_time_sync = base.rollout_s * (64.0 / 48.0)
    t_time_sync = (base.logprob_s + base.train_s) * (64.0 / 16.0)
    openrlhf_sync = 2.4
    # In synchronous disaggregated mode, train pool idles during rollout and vice versa
    openrlhf_step = r_time_sync + base.verify_s + t_time_sync + openrlhf_sync
    openrlhf_busy_gpu_s = 48.0 * (r_time_sync / 1.35) + 16.0 * t_time_sync
    openrlhf_util = 100.0 * openrlhf_busy_gpu_s / (num_gpus * openrlhf_step)

    # 3. slime / AReaL Async Disaggregated (48 Rollout + 16 Train, continuous buffer, 1-step overlap)
    # Continuous rollout eliminates wave-tail barrier (skew drops 1.35 -> 1.06); rollout & train overlap
    r_time_async = (base.rollout_s / 1.35) * 1.06 * (64.0 / 48.0)
    slime_sync = 1.9
    slime_step = max(r_time_async, t_time_sync) + slime_sync
    slime_busy_gpu_s = 48.0 * (r_time_async / 1.06) + 16.0 * t_time_sync
    slime_util = min(98.0, 100.0 * slime_busy_gpu_s / (num_gpus * slime_step))

    return [
        TopologyRow(
            framework="verl (HybridEngine 共置)",
            placement="64卡全共置 (3D重切分)",
            step_time_s=verl_step,
            throughput_tok_s_gpu=total_resp_tokens / (verl_step * num_gpus),
            gpu_util_pct=verl_util,
            reshard_or_sync_s=verl_reshard,
            max_staleness=0,
        ),
        TopologyRow(
            framework="OpenRLHF (Ray 同步分离)",
            placement="48 Rollout + 16 Train",
            step_time_s=openrlhf_step,
            throughput_tok_s_gpu=total_resp_tokens / (openrlhf_step * num_gpus),
            gpu_util_pct=openrlhf_util,
            reshard_or_sync_s=openrlhf_sync,
            max_staleness=0,
        ),
        TopologyRow(
            framework="slime (异步缓冲分离)",
            placement="48 Rollout + 16 Train",
            step_time_s=slime_step,
            throughput_tok_s_gpu=total_resp_tokens / (slime_step * num_gpus),
            gpu_util_pct=slime_util,
            reshard_or_sync_s=slime_sync,
            max_staleness=1,
        ),
    ]


def simulate_async_staleness(
    base_rollout_mean_s: float = 32.0,
    train_s: float = 14.0,
    p99_skew: float = 3.2,
    per_step_kl: float = 0.018,
    num_gpus: int = 64,
    tokens_per_step: int = 512 * 8 * 4096,
    seed: int = 42,
) -> list[StalenessRow]:
    """Quantify throughput vs policy lag and Effective Sample Size (ESS) as staleness k grows.

    Under importance sampling with log-ratio variance proportional to k * 2 * per_step_kl:
      Var(rho) = exp(sigma_log^2) - 1,  ESS / N = 1 / (1 + Var(rho)) = exp(-sigma_log^2).
    """
    rng = random.Random(seed)
    rows: list[StalenessRow] = []
    configs = (
        (0, "严格同步 (k=0, 屏障等待)"),
        (1, "单步异步 (k=1, One-Step Off-Policy)"),
        (2, "有界异步 (k=2, 缓冲队列)"),
        (4, "深度异步 (k=4, 高漂移风险)"),
    )
    # Generate deterministic sample of batch wave tails
    wave_max_factor = 1.0 + (p99_skew - 1.0) * 0.45
    for k, label in configs:
        if k == 0:
            step_s = base_rollout_mean_s * wave_max_factor + train_s + 2.5
            bubble_pct = 100.0 * (step_s - (base_rollout_mean_s + train_s)) / step_s
            mean_lag = 0.0
        else:
            # Async pipeline absorbs tail into continuous stream and overlaps train with rollout
            tail_residual = 1.0 + (wave_max_factor - 1.0) / (k + 2.5)
            roll_eff = base_rollout_mean_s * tail_residual
            step_s = max(roll_eff, train_s) + 1.8
            bubble_pct = 100.0 * max(0.0, step_s - base_rollout_mean_s) / step_s
            mean_lag = 0.65 * k + 0.05 * rng.random()

        # Importance ratio log-variance grows linearly with lag * 2 * step_KL
        sigma_sq = mean_lag * 2.0 * per_step_kl * 8.0
        rho_var = math.exp(sigma_sq) - 1.0
        ess_ratio = 1.0 / (1.0 + rho_var)
        tok_s_gpu = tokens_per_step / (step_s * num_gpus)
        rows.append(
            StalenessRow(
                staleness_k=k,
                label=label,
                step_time_s=step_s,
                throughput_tok_s_gpu=tok_s_gpu,
                bubble_pct=bubble_pct,
                mean_lag=mean_lag,
                rho_var=rho_var,
                ess_ratio=ess_ratio,
            )
        )
    return rows


def simulate_control_plane_scaling(
    tokens_per_gpu_batch: int = 262144,
    bytes_per_token_handoff: float = 2048.0,
) -> list[ControlPlaneRow]:
    """Compare naive driver data-passing vs SPMD metadata-only Ray worker group RPC.

    - Bad pattern (Driver data pass): every GPU ships rollout tensors, masks, logprobs,
      top-k logit summaries, and advantage payloads (~2048 B/tok across 4 stage handoffs)
      through a single Ray driver node (capped at ~4.5 GB/s NIC + Plasma serialization).
    - Good pattern (SPMD RayWorkerGroup): driver sends only ~4 KiB control RPCs per worker
      while tensors stay resident on GPU workers and exchange over NCCL/Ray ObjectRef.
    """
    rows: list[ControlPlaneRow] = []
    for gpus in (8, 32, 64, 256, 512):
        # Payload per step if tensors bounce through driver across 4 stage handoffs
        total_data_gb = (gpus * tokens_per_gpu_batch * bytes_per_token_handoff) / 1e9
        # Single-driver NIC + Ray plasma store serialization bottleneck ~ 4.5 GB/s
        driver_s = 0.08 + total_data_gb / 4.5 + 0.002 * gpus
        driver_mem_gib = total_data_gb * 1.4 / 1.07374

        # SPMD control plane: parallel dispatch of lightweight metadata RPCs (tree/batch fanout)
        spmd_s = 0.015 + 0.00035 * gpus + 0.012 * math.log2(gpus)
        spmd_mem_gib = 0.25 + 0.0015 * gpus

        rows.append(
            ControlPlaneRow(
                num_gpus=gpus,
                driver_data_pass_s=driver_s,
                spmd_meta_rpc_s=spmd_s,
                driver_mem_gib=driver_mem_gib,
                spmd_mem_gib=spmd_mem_gib,
                speedup_x=driver_s / spmd_s,
            )
        )
    return rows


def run_step_profile() -> None:
    print("=== 场景 1：64x H100 单步 RL 训练四阶段时间账（B=512, G=8, L_prompt=1024） ===")
    print(f"{'模型':<16} {'L_resp':>7} {'Rollout':>8} {'Logprob':>8} {'Verify':>7} {'Train':>7} {'Sync':>6} {'总计(s)':>8} {'Rollout%':>9}")
    print("-" * 86)
    for r in simulate_step_profiles():
        print(
            f"{r.model_name:<16} {r.resp_len:>7d} {r.rollout_s:>7.1f}s {r.logprob_s:>7.1f}s "
            f"{r.verify_s:>6.1f}s {r.train_s:>6.1f}s {r.sync_s:>5.1f}s {r.total_s:>7.1f}s {r.rollout_pct:>8.1f}%"
        )
    print()


def run_topology() -> None:
    print("=== 场景 2：verl vs OpenRLHF vs slime 执行拓扑对照（Qwen3-8B 长推理, 64x H100, L=16384） ===")
    print(f"{'框架与模式':<26} {'卡池部署':<22} {'步耗时(s)':>10} {'tok/s/GPU':>10} {'GPU利用率':>10} {'重切/同步':>9} {'最大滞后':>8}")
    print("-" * 100)
    for r in simulate_topologies():
        print(
            f"{r.framework:<26} {r.placement:<22} {r.step_time_s:>10.1f} "
            f"{r.throughput_tok_s_gpu:>10.0f} {r.gpu_util_pct:>9.1f}% "
            f"{r.reshard_or_sync_s:>8.1f}s {r.max_staleness:>8d}"
        )
    print()


def run_async_staleness() -> None:
    print("=== 场景 3：同步屏障 vs 有界异步流水线（吞吐、气泡与有效样本比 ESS） ===")
    print(f"{'流水策略':<34} {'步耗时(s)':>9} {'tok/s/GPU':>10} {'气泡%':>7} {'均滞后':>7} {'Var(rho)':>9} {'ESS比例':>8}")
    print("-" * 90)
    for r in simulate_async_staleness():
        print(
            f"{r.label:<34} {r.step_time_s:>9.1f} {r.throughput_tok_s_gpu:>10.0f} "
            f"{r.bubble_pct:>6.1f}% {r.mean_lag:>7.2f} {r.rho_var:>9.3f} {r.ess_ratio * 100:>7.1f}%"
        )
    print()


def run_control_plane() -> None:
    print("=== 场景 4：控制面扩展账（Driver 传张量 vs SPMD 纯元数据 RPC，8 到 512 卡） ===")
    print(f"{'集群规模':>8} {'Driver传数(s)':>14} {'SPMD元数据(s)':>14} {'Driver内存GiB':>14} {'SPMD内存GiB':>12} {'加速比':>8}")
    print("-" * 76)
    for r in simulate_control_plane_scaling():
        print(
            f"{r.num_gpus:>8d} {r.driver_data_pass_s:>14.2f} {r.spmd_meta_rpc_s:>14.3f} "
            f"{r.driver_mem_gib:>14.1f} {r.spmd_mem_gib:>12.2f} {r.speedup_x:>7.1f}x"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-08 Hybrid Engine & RL System Architecture Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "step-profile", "topology", "async-staleness", "control-plane"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "step-profile"):
        run_step_profile()
    if args.scenario in ("all", "topology"):
        run_topology()
    if args.scenario in ("all", "async-staleness"):
        run_async_staleness()
    if args.scenario in ("all", "control-plane"):
        run_control_plane()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
