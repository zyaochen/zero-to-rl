#!/usr/bin/env python3
"""Colocate vs disaggregated HBM scheduling, Sleep Mode, and GPU pool sizing simulator (RL-09).

Pure Python 3.9+ standard library. Imports shared baselines from ``common/rl_specs.py``.

Scenarios:
  mem-budget      Colocate per-GPU HBM breakdown (Naive vs Sleep L1 vs Sleep L2 + Offload)
  sleep-overhead  PCIe Gen5 offload/reload latency and CUDA Graph recapture overhead
  pool-ratio      Disaggregated Rollout:Train GPU pool split optimization and starvation
  cost-crossover  Colocate vs Sync/Async Disagg $/1M effective tokens across cluster scales
  all             Run all four scenarios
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

from common.rl_specs import GIB, GPUS, MODELS, adamw_state_bytes_per_param


@dataclass(frozen=True)
class MemBudgetRow:
    """Per-GPU HBM peak and KV headroom under colocate scheduling modes."""

    mode: str
    model_name: str
    gpu_name: str
    train_state_gib: float
    rollout_weight_gib: float
    activation_gib: float
    kv_headroom_gib: float
    peak_hbm_gib: float
    oom: bool
    max_conc_seqs_4k: int


@dataclass(frozen=True)
class SleepOverheadRow:
    """PCIe offload/wake transition latency and step overhead ratio."""

    model_name: str
    world_size: int
    offload_gib_gpu: float
    pcie_transfer_s: float
    graph_recapture_s: float
    total_switch_s: float
    overhead_pct_2k: float
    overhead_pct_8k: float


@dataclass(frozen=True)
class PoolRatioRow:
    """Disaggregated GPU split metrics on a 64-GPU cluster."""

    n_rollout: int
    n_train: int
    rollout_time_s: float
    train_time_s: float
    bottleneck: str
    async_step_s: float
    cluster_util_pct: float
    tok_s_per_gpu: float


@dataclass(frozen=True)
class CrossoverRow:
    """Cost per 1M effective response tokens across cluster sizes and skew levels."""

    num_gpus: int
    skew_label: str
    colocate_usd_1m: float
    sync_disagg_usd_1m: float
    async_disagg_usd_1m: float
    winner: str


def compute_colocate_memory(
    model_key: str,
    gpu_key: str = "h100-80g",
    world_size: int = 8,
    tp_rollout: int = 1,
    activation_gib: float = 12.0,
) -> list[MemBudgetRow]:
    """Compare Naive Colocate, Sleep Level 1 (KV discard), and Sleep Level 2 (KV+Weights offload)."""
    m = MODELS[model_key]
    g = GPUS[gpu_key]
    # Static FSDP ZeRO-3 training state per GPU: 16 B/param / world_size
    train_bpp = adamw_state_bytes_per_param(zero_stage=3, world_size=world_size)
    train_state_gib = m.params_b * 1e9 * train_bpp / GIB
    # Rollout BF16 weights per GPU (sharded by tp_rollout)
    rollout_w_gib = m.weight_gib(2.0) / tp_rollout
    # KV cache size for one 4096-token sequence per GPU
    kv_4k_gib = (4096 * m.kv_bytes_per_token(2.0) / tp_rollout) / GIB
    # CUDA context & allocator fragmentation reserve
    reserve_gib = 4.0

    rows: list[MemBudgetRow] = []

    # Mode 1: Naive colocate (FSDP states + Rollout weights + Activation + minimum 16 GiB KV all resident)
    naive_kv = 16.0
    naive_peak = train_state_gib + rollout_w_gib + activation_gib + naive_kv + reserve_gib
    naive_headroom = max(0.0, g.hbm_gib - (train_state_gib + rollout_w_gib + reserve_gib))
    rows.append(
        MemBudgetRow(
            mode="朴素共置 (双份常驻)",
            model_name=m.name,
            gpu_name=g.name,
            train_state_gib=train_state_gib,
            rollout_weight_gib=rollout_w_gib,
            activation_gib=activation_gib,
            kv_headroom_gib=naive_headroom,
            peak_hbm_gib=naive_peak,
            oom=naive_peak > g.hbm_gib,
            max_conc_seqs_4k=int(naive_headroom / kv_4k_gib) if kv_4k_gib > 0 else 0,
        )
    )

    # Mode 2: Sleep Level 1 (Discard KV during train, offload optimizer during rollout; rollout weights stay in HBM)
    # Train phase peak: train_state + rollout_weights + activation + reserve
    l1_train_peak = train_state_gib + rollout_w_gib + activation_gib + reserve_gib
    # Rollout phase: only rollout weights + reserve + KV (train optimizer offloaded to CPU)
    l1_kv_headroom = max(0.0, g.hbm_gib - rollout_w_gib - reserve_gib)
    rows.append(
        MemBudgetRow(
            mode="Sleep L1 (清KV+卸载优化器)",
            model_name=m.name,
            gpu_name=g.name,
            train_state_gib=train_state_gib,
            rollout_weight_gib=rollout_w_gib,
            activation_gib=activation_gib,
            kv_headroom_gib=l1_kv_headroom,
            peak_hbm_gib=l1_train_peak,
            oom=l1_train_peak > g.hbm_gib,
            max_conc_seqs_4k=int(l1_kv_headroom / kv_4k_gib) if kv_4k_gib > 0 else 0,
        )
    )

    # Mode 3: Sleep Level 2 (Release KV + offload rollout weights to CPU during train; offload full FSDP during rollout)
    # Train phase peak: train_state + activation + reserve (rollout engine asleep at ~0.5 GiB metadata)
    l2_train_peak = train_state_gib + activation_gib + reserve_gib + 0.5
    l2_kv_headroom = max(0.0, g.hbm_gib - rollout_w_gib - reserve_gib)
    rows.append(
        MemBudgetRow(
            mode="Sleep L2 (全卸载+CuMem释放)",
            model_name=m.name,
            gpu_name=g.name,
            train_state_gib=train_state_gib,
            rollout_weight_gib=0.5,
            activation_gib=activation_gib,
            kv_headroom_gib=l2_kv_headroom,
            peak_hbm_gib=l2_train_peak,
            oom=l2_train_peak > g.hbm_gib,
            max_conc_seqs_4k=int(l2_kv_headroom / kv_4k_gib) if kv_4k_gib > 0 else 0,
        )
    )
    return rows


def simulate_sleep_overhead(
    pcie_eff_gb_s: float = 42.0,
) -> list[SleepOverheadRow]:
    """Compute bidirectional PCIe Gen5 offload/wake time per step under Sleep L2 + FSDP offload.

    Each RL step switches twice:
      Rollout -> Train: offload rollout weights (optional if synced from FSDP) + reload FSDP states
      Train -> Rollout: offload FSDP states (16 B/p / world_size) + wake rollout weights (from GPU reshard)
    Under Sleep L2, rollout weights are discarded on sleep and resharded from FSDP on wake,
    so net H2D + D2H PCIe traffic per GPU per step ~= 2 * FSDP_shard_gib + 0.5 * rollout_weight_shard_gib.
    Using CuMemAllocator virtual memory preservation avoids CUDA Graph recapture (~0.25s vs 4-12s).
    """
    configs = (
        ("qwen3-8b", 8, 1, 22.0, 74.0),
        ("qwen3.8-27b", 16, 2, 34.0, 118.0),
        ("qwen3.5-35b-a3b", 16, 2, 26.0, 88.0),
        ("llama3-70b", 64, 4, 48.0, 165.0),
    )
    rows: list[SleepOverheadRow] = []
    for key, ws, tp, step_2k_s, step_8k_s in configs:
        m = MODELS[key]
        fsdp_shard_gib = m.params_b * 1e9 * adamw_state_bytes_per_param(3, ws) / GIB
        rollout_shard_gib = m.weight_gib(2.0) / tp
        # Round-trip FSDP offload+reload (2x) + rollout sleep/wake metadata
        total_xfer_gib = 2.0 * fsdp_shard_gib + 0.5 * rollout_shard_gib
        xfer_s = (total_xfer_gib * 1.07374) / pcie_eff_gb_s
        # CuMemAllocator preserves graph addresses; only 0.25s metadata/barrier overhead
        recapture_s = 0.25
        switch_s = xfer_s + recapture_s
        rows.append(
            SleepOverheadRow(
                model_name=m.name,
                world_size=ws,
                offload_gib_gpu=total_xfer_gib,
                pcie_transfer_s=xfer_s,
                graph_recapture_s=recapture_s,
                total_switch_s=switch_s,
                overhead_pct_2k=100.0 * switch_s / (step_2k_s + switch_s),
                overhead_pct_8k=100.0 * switch_s / (step_8k_s + switch_s),
            )
        )
    return rows


def optimal_rollout_ratio(rollout_gpu_s: float, train_gpu_s: float) -> float:
    """Closed-form continuous optimal Rollout GPU fraction r* = C_gen / (C_gen + C_train)."""
    if rollout_gpu_s <= 0.0 or train_gpu_s <= 0.0:
        raise ValueError("rollout_gpu_s and train_gpu_s must be > 0")
    return rollout_gpu_s / (rollout_gpu_s + train_gpu_s)


def simulate_pool_ratio_sweep(
    total_gpus: int = 64,
    rollout_gpu_s: float = 2400.0,
    train_gpu_s: float = 800.0,
    tokens_per_step: int = 512 * 8 * 4096,
    sync_s: float = 2.0,
) -> list[PoolRatioRow]:
    """Sweep Rollout:Train GPU splits on a 64-GPU disaggregated cluster.

    Default workload: Qwen3.8-27B @ L=4096 where Rollout consumes 2,400 GPU-s/step
    and Train+Logprob consumes 800 GPU-s/step (theoretical optimum r* = 75%, 48:16).
    """
    rows: list[PoolRatioRow] = []
    for n_roll in (16, 24, 32, 40, 48, 52, 56):
        n_train = total_gpus - n_roll
        t_roll = rollout_gpu_s / n_roll
        t_train = train_gpu_s / n_train
        bottleneck = "Rollout受限" if t_roll > t_train else ("Train受限" if t_train > t_roll else "完美均衡")
        step_s = max(t_roll, t_train) + sync_s
        busy_gpu_s = rollout_gpu_s + train_gpu_s
        util_pct = 100.0 * busy_gpu_s / (total_gpus * step_s)
        tok_s_gpu = tokens_per_step / (step_s * total_gpus)
        rows.append(
            PoolRatioRow(
                n_rollout=n_roll,
                n_train=n_train,
                rollout_time_s=t_roll,
                train_time_s=t_train,
                bottleneck=bottleneck,
                async_step_s=step_s,
                cluster_util_pct=util_pct,
                tok_s_per_gpu=tok_s_gpu,
            )
        )
    return rows


def simulate_cost_crossover(
    gpu_key: str = "h100-80g",
    rollout_gpu_s_per_m_tok: float = 143.0,
    train_gpu_s_per_m_tok: float = 47.0,
) -> list[CrossoverRow]:
    """Compare $/1M effective tokens across cluster scales and tail skew for 3 placement modes."""
    g = GPUS[gpu_key]
    usd_per_gpu_s = g.hourly_usd / 3600.0
    base_work_gpu_s = rollout_gpu_s_per_m_tok + train_gpu_s_per_m_tok

    rows: list[CrossoverRow] = []
    for num_gpus in (8, 32, 64, 256, 512):
        for skew_label, tail_factor in (("低偏斜 (P99/P50=1.5x)", 1.18), ("高偏斜 (P99/P50=4.0x)", 1.72)):
            # 1. Colocate: suffers wave tail barrier + Sleep/FSDP offload switch overhead (scales slightly with cluster)
            switch_overhead = 0.08 + 0.025 * math.log2(num_gpus / 8.0)
            coloc_gpu_s = (
                rollout_gpu_s_per_m_tok * tail_factor + train_gpu_s_per_m_tok
            ) * (1.0 + switch_overhead)
            coloc_usd = coloc_gpu_s * usd_per_gpu_s

            # 2. Sync Disaggregated (fixed 75:25 split): no overlap + quantization loss at small N
            split_eff = 0.90 if num_gpus <= 8 else 0.96
            sync_disagg_gpu_s = (
                (rollout_gpu_s_per_m_tok * tail_factor / 0.75)
                + (train_gpu_s_per_m_tok / 0.25)
            ) / split_eff
            # Wait: above sums both pools sequentially because sync disagg stalls one pool while the other runs
            # Total cluster GPU-seconds = N * (T_roll + T_train) = (C_roll/0.75 + C_train/0.25)
            sync_disagg_usd = sync_disagg_gpu_s * usd_per_gpu_s

            # 3. Async Disaggregated: absorbs tail via continuous queue, pays weight broadcast + slight pool mismatch
            # Small cluster (8 GPUs) has coarse split granularity (e.g., 6:2 vs 4:4) & fixed sync overhead
            coarse_penalty = 1.28 if num_gpus == 8 else (1.10 if num_gpus == 32 else 1.04)
            async_tail = 1.0 + (tail_factor - 1.0) * 0.12
            async_sync_overhead = 0.03 + 0.015 * math.log2(num_gpus / 8.0)
            # Effective cluster time = max(C_roll/0.75, C_train/0.25) / N -> GPU-s = max(...)
            async_gpu_s = (
                max(
                    rollout_gpu_s_per_m_tok * async_tail / 0.75,
                    train_gpu_s_per_m_tok / 0.25,
                )
                * coarse_penalty
                * (1.0 + async_sync_overhead)
            )
            # Sanity floor >= base_work_gpu_s
            async_gpu_s = max(base_work_gpu_s, async_gpu_s)
            async_usd = async_gpu_s * usd_per_gpu_s

            best_val = min(coloc_usd, sync_disagg_usd, async_usd)
            winner = "共置胜出" if best_val == coloc_usd else ("异步分离胜出" if best_val == async_usd else "同步分离胜出")
            rows.append(
                CrossoverRow(
                    num_gpus=num_gpus,
                    skew_label=skew_label,
                    colocate_usd_1m=coloc_usd,
                    sync_disagg_usd_1m=sync_disagg_usd,
                    async_disagg_usd_1m=async_usd,
                    winner=winner,
                )
            )
    return rows


def run_mem_budget() -> None:
    print("=== 场景 1：共置模式单卡 HBM 峰值与 KV 余量账（H100 80G） ===")
    print(f"{'模型':<13} {'调度模式':<24} {'训练态GiB':>9} {'推理权重':>9} {'峰值HBM':>9} {'OOM':>5} {'KV余量':>8} {'4K并发':>7}")
    print("-" * 92)
    for key, ws, tp in (("qwen3-8b", 8, 1), ("qwen3.8-27b", 8, 2), ("llama3-70b", 32, 4)):
        for r in compute_colocate_memory(key, "h100-80g", ws, tp):
            print(
                f"{r.model_name:<13} {r.mode:<24} {r.train_state_gib:>8.1f}G "
                f"{r.rollout_weight_gib:>8.1f}G {r.peak_hbm_gib:>8.1f}G "
                f"{('YES' if r.oom else 'NO'):>5} {r.kv_headroom_gib:>7.1f}G {r.max_conc_seqs_4k:>7d}"
            )
    print()


def run_sleep_overhead() -> None:
    print("=== 场景 2：Sleep Mode L2 + FSDP 卸载切换耗时账（PCIe Gen5 有效 42 GB/s） ===")
    print(f"{'模型':<16} {'卡数':>5} {'单卡搬运GiB':>12} {'PCIe耗时':>9} {'恢复耗时':>9} {'总切换':>8} {'2K占比':>8} {'8K占比':>8}")
    print("-" * 84)
    for r in simulate_sleep_overhead():
        print(
            f"{r.model_name:<16} {r.world_size:>5d} {r.offload_gib_gpu:>11.1f}G "
            f"{r.pcie_transfer_s:>8.2f}s {r.graph_recapture_s:>8.2f}s {r.total_switch_s:>7.2f}s "
            f"{r.overhead_pct_2k:>7.1f}% {r.overhead_pct_8k:>7.1f}%"
        )
    print()


def run_pool_ratio() -> None:
    r_star = optimal_rollout_ratio(2400.0, 800.0)
    print(f"=== 场景 3：64 卡分离池 Rollout:Train 配比扫描（理论最优 r* = {r_star * 100:.1f}% = 48:16） ===")
    print(f"{'Rollout:Train':<14} {'Rollout(s)':>11} {'Train(s)':>10} {'瓶颈侧':<12} {'异步步时(s)':>12} {'集群利用率':>10} {'tok/s/GPU':>10}")
    print("-" * 86)
    for r in simulate_pool_ratio_sweep():
        split = f"{r.n_rollout}:{r.n_train}"
        print(
            f"{split:<14} {r.rollout_time_s:>11.1f} {r.train_time_s:>10.1f} "
            f"{r.bottleneck:<12} {r.async_step_s:>12.1f} {r.cluster_util_pct:>9.1f}% {r.tok_s_per_gpu:>10.0f}"
        )
    print()


def run_cost_crossover() -> None:
    print("=== 场景 4：共置 vs 同步分离 vs 异步分离每百万有效 Token 成本（H100 @ $2.80/hr） ===")
    print(f"{'规模':>6} {'长度偏斜':<22} {'共置($/1M)':>11} {'同步分离($/1M)':>15} {'异步分离($/1M)':>15} {'胜出方案':<12}")
    print("-" * 86)
    for r in simulate_cost_crossover():
        print(
            f"{r.num_gpus:>6d} {r.skew_label:<22} ${r.colocate_usd_1m:>10.4f} "
            f"${r.sync_disagg_usd_1m:>14.4f} ${r.async_disagg_usd_1m:>14.4f} {r.winner:<12}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-09 Colocate vs Disaggregated Placement Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "mem-budget", "sleep-overhead", "pool-ratio", "cost-crossover"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "mem-budget"):
        run_mem_budget()
    if args.scenario in ("all", "sleep-overhead"):
        run_sleep_overhead()
    if args.scenario in ("all", "pool-ratio"):
        run_pool_ratio()
    if args.scenario in ("all", "cost-crossover"):
        run_cost_crossover()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
