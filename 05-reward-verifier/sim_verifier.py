#!/usr/bin/env python3
"""Reward model and RLVR verifier engineering simulator (RL-05).

Pure Python 3.9+ standard library. Uses shared model and GPU specs from
``common/rl_specs.py`` so memory, compute, and cost numbers stay aligned
with the rest of zero-to-rl.

Scenarios:
  bt-loss     Bradley-Terry preference loss, label noise, and ORM vs PRM SNR
  hacking     Goodhart reward overoptimization scaling (proxy RM vs RLVR)
  sandbox     RLVR sandbox queue, timeout tail, and synchronous step bubble
  throughput  GPU scalar RM vs CPU verifier cluster sizing and hourly cost
  all         Run all four scenarios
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
class BtPoint:
    """Bradley-Terry loss and gradient metrics at a given reward margin."""

    margin: float
    noise_rate: float
    loss: float
    grad_mag: float
    win_prob: float


@dataclass(frozen=True)
class CreditSnrRow:
    """ORM vs PRM credit-assignment signal-to-noise comparison."""

    reasoning_steps: int
    orm_snr: float
    prm_snr: float
    snr_gain: float


@dataclass(frozen=True)
class GoodhartRow:
    """Gold vs proxy reward trajectory under Gao et al. scaling law."""

    kl_sqrt: float
    kl_div: float
    proxy_reward: float
    gold_1_5b: float
    gold_8b: float
    gold_70b: float
    gold_rlvr: float


@dataclass(frozen=True)
class SandboxResult:
    """Discrete-event simulation metrics for a batch of RLVR verifications."""

    name: str
    tasks: int
    workers: int
    timeout_s: float
    timeout_rate: float
    p50_ms: float
    p99_ms: float
    makespan_s: float
    worker_util: float
    gpu_bubble_pct: float


@dataclass(frozen=True)
class CostSizingRow:
    """Throughput and cost comparison between GPU scalar RM and CPU RLVR."""

    verifier_type: str
    target_rate_rps: float
    unit_capacity_rps: float
    replicas: int
    units_needed: int
    hbm_or_ram_gib: float
    hourly_usd: float
    cost_per_1m_verifications_usd: float


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bradley_terry_loss(
    margin: float,
    target_margin: float = 0.0,
    noise_rate: float = 0.0,
) -> BtPoint:
    """Compute expected Bradley-Terry loss under symmetric preference label noise.

    With label flip probability eta:
      E[L] = (1 - eta) * softplus(-(margin - m)) + eta * softplus(margin - m)
    """
    if not 0.0 <= noise_rate <= 0.5:
        raise ValueError("noise_rate must be in [0.0, 0.5]")
    delta = margin - target_margin
    # Numerically stable log(1 + exp(-x))
    loss_pos = math.log1p(math.exp(-delta)) if delta >= 0 else -delta + math.log1p(math.exp(delta))
    loss_neg = math.log1p(math.exp(delta)) if delta <= 0 else delta + math.log1p(math.exp(-delta))
    loss = (1.0 - noise_rate) * loss_pos + noise_rate * loss_neg
    # Expected gradient magnitude w.r.t. delta: |(1 - eta)*(-sig(-delta)) + eta*sig(delta)|
    grad = -(1.0 - noise_rate) * sigmoid(-delta) + noise_rate * sigmoid(delta)
    return BtPoint(
        margin=margin,
        noise_rate=noise_rate,
        loss=loss,
        grad_mag=abs(grad),
        win_prob=sigmoid(delta),
    )


def orm_vs_prm_snr(
    reasoning_steps: int,
    step_signal: float = 1.0,
    step_noise_std: float = 1.0,
) -> CreditSnrRow:
    """Compare per-step credit assignment SNR between terminal ORM and dense PRM.

    In ORM, a single outcome signal must assign credit across K steps, so variance
    of the credit estimate for a target step scales linearly with K (uncorrelated
    intermediate steps contribute (K - 1) noise terms), reducing SNR by 1 / sqrt(K).
    In PRM, each step receives a local verification score (with small verification
    noise factor 0.35), keeping SNR nearly invariant to reasoning depth.
    """
    if reasoning_steps < 1:
        raise ValueError("reasoning_steps must be >= 1")
    orm_snr = step_signal / (step_noise_std * math.sqrt(reasoning_steps))
    # PRM verifies local step validity with residual verifier error 0.35 * step_noise_std
    prm_snr = step_signal / (step_noise_std * math.sqrt(1.0 + 0.12 * math.log2(reasoning_steps)))
    return CreditSnrRow(
        reasoning_steps=reasoning_steps,
        orm_snr=orm_snr,
        prm_snr=prm_snr,
        snr_gain=prm_snr / orm_snr,
    )


def goodhart_gold_reward(kl_sqrt: float, alpha: float, beta: float) -> float:
    """Gao et al. (2023) reward overoptimization scaling law: R(d) = d * (alpha - beta * log(d))."""
    if kl_sqrt <= 0.0:
        return 0.0
    if beta <= 0.0:
        return alpha * kl_sqrt
    return kl_sqrt * (alpha - beta * math.log(kl_sqrt))


def peak_goodhart_kl(alpha: float, beta: float) -> tuple[float, float]:
    """Return (d_star, kl_star) where gold reward peaks under Gao et al. scaling."""
    if beta <= 0.0:
        return (math.inf, math.inf)
    d_star = math.exp(alpha / beta - 1.0)
    return (d_star, d_star * d_star)


def simulate_goodhart_sweep() -> list[GoodhartRow]:
    """Sweep sqrt(KL) from 0.25 to 6.0 across RM parameter scales vs RLVR."""
    # Calibrated (alpha, beta) coefficients reflecting larger RM delaying collapse
    # 1.5B proxy: peaks at d* = exp(1.30/0.65 - 1) = e^1 = 2.72 (KL ~ 7.39)
    # 8B proxy:   peaks at d* = exp(1.38/0.58 - 1) = 3.97 (KL ~ 15.78)
    # 70B proxy:  peaks at d* = exp(1.48/0.50 - 1) = 7.10 (KL ~ 50.40)
    # RLVR exact: zero proxy-gold gap on verifiable objective (sublinear saturation)
    rows: list[GoodhartRow] = []
    for d in (0.25, 0.50, 1.00, 1.50, 2.00, 2.72, 3.50, 4.50, 6.00):
        proxy = 1.55 * d
        g_1_5b = goodhart_gold_reward(d, alpha=1.30, beta=0.65)
        g_8b = goodhart_gold_reward(d, alpha=1.38, beta=0.58)
        g_70b = goodhart_gold_reward(d, alpha=1.48, beta=0.50)
        # Verifiable reward saturates monotonically without collapsing below 0
        g_rlvr = 4.20 * (1.0 - math.exp(-0.42 * d))
        rows.append(
            GoodhartRow(
                kl_sqrt=d,
                kl_div=d * d,
                proxy_reward=proxy,
                gold_1_5b=g_1_5b,
                gold_8b=g_8b,
                gold_70b=g_70b,
                gold_rlvr=g_rlvr,
            )
        )
    return rows


def simulate_sandbox_queue(
    name: str,
    tasks: int,
    workers: int,
    base_ms: float,
    tail_prob: float,
    tail_ms: float,
    timeout_s: float,
    timeout_rate: float,
    rollout_step_s: float = 18.0,
    seed: int = 42,
) -> SandboxResult:
    """Simulate a pool of CPU verifier workers processing one RL batch.

    Uses a deterministic min-heap dispatch (greedy earliest-free worker) to capture
    real queueing makespan and head-of-line timeout tail effects.
    """
    import heapq

    if tasks < 1 or workers < 1:
        raise ValueError("tasks and workers must be >= 1")
    rng = random.Random(seed)
    durations_s: list[float] = []
    for _ in range(tasks):
        u = rng.random()
        if u < timeout_rate:
            dur = timeout_s
        elif u < timeout_rate + tail_prob:
            # Heavy-tail slow symbolic check or large test suite
            dur = min(timeout_s, (tail_ms / 1000.0) * rng.lognormvariate(0.0, 0.35))
        else:
            dur = min(timeout_s, (base_ms / 1000.0) * rng.lognormvariate(0.0, 0.25))
        durations_s.append(dur)

    worker_free = [0.0] * workers
    heapq.heapify(worker_free)
    total_busy_s = 0.0
    for dur in durations_s:
        free_at = heapq.heappop(worker_free)
        finish_at = free_at + dur
        total_busy_s += dur
        heapq.heappush(worker_free, finish_at)

    makespan_s = max(worker_free)
    sorted_ms = sorted(d * 1000.0 for d in durations_s)
    p50_ms = sorted_ms[int(0.50 * (tasks - 1))]
    p99_ms = sorted_ms[int(0.99 * (tasks - 1))]
    util = total_busy_s / (workers * makespan_s) if makespan_s > 0 else 0.0
    gpu_bubble_pct = 100.0 * makespan_s / (rollout_step_s + makespan_s)
    return SandboxResult(
        name=name,
        tasks=tasks,
        workers=workers,
        timeout_s=timeout_s,
        timeout_rate=timeout_rate,
        p50_ms=p50_ms,
        p99_ms=p99_ms,
        makespan_s=makespan_s,
        worker_util=util,
        gpu_bubble_pct=gpu_bubble_pct,
    )


def simulate_throughput_cost(
    target_rps: float = 256.0,
    seq_len: int = 3072,
    mfu: float = 0.45,
) -> list[CostSizingRow]:
    """Compare GPU scalar RM serving vs CPU RLVR sandbox pools at a fixed verification rate.

    Target rate default: 4,096 trajectories every 16 s -> 256 trajectories/s.
    """
    h100 = GPUS["h100-80g"]
    rows: list[CostSizingRow] = []

    # 1. GPU Scalar Reward Models (forward-only prefill: 2 * N_active * seq_len FLOPs)
    for model_key, label in (
        ("qwen3-8b", "GPU RM: Qwen3-8B (H100)"),
        ("qwen3.8-27b", "GPU RM: Qwen3.8-27B (H100)"),
        ("llama3-70b", "GPU RM: Llama-3-70B (H100 TP2)"),
    ):
        m = MODELS[model_key]
        flops_per_req = m.prefill_flops_per_token() * seq_len
        eff_flops_s = h100.bf16_tflops * 1e12 * mfu
        # TP2 required for 70B BF16 weights (131.5 GiB > 80 GiB)
        tp = 2 if m.weight_gib(2.0) > h100.hbm_gib * 0.85 else 1
        unit_rps = (eff_flops_s * tp) / flops_per_req
        replicas = math.ceil(target_rps / unit_rps)
        gpus_needed = replicas * tp
        hourly = gpus_needed * h100.hourly_usd
        cost_1m = (hourly / (target_rps * 3600.0)) * 1e6
        rows.append(
            CostSizingRow(
                verifier_type=label,
                target_rate_rps=target_rps,
                unit_capacity_rps=unit_rps,
                replicas=replicas,
                units_needed=gpus_needed,
                hbm_or_ram_gib=m.weight_gib(2.0) * replicas,
                hourly_usd=hourly,
                cost_per_1m_verifications_usd=cost_1m,
            )
        )

    # 2. CPU RLVR Verifier Nodes (64-vCPU compute node @ $2.20/hr, 128 GiB RAM)
    cpu_node_usd = 2.20
    for label, avg_core_ms, workers_per_node in (
        ("CPU RLVR: 数学规则+SymPy (64c节点)", 18.0, 64),
        ("CPU RLVR: 代码沙箱暖池 (64c节点)", 480.0, 48),
        ("CPU RLVR: 代码沙箱含5%超时 (64c节点)", 1250.0, 48),
    ):
        unit_rps = workers_per_node * (1000.0 / avg_core_ms)
        nodes = math.ceil(target_rps / unit_rps)
        hourly = nodes * cpu_node_usd
        cost_1m = (hourly / (target_rps * 3600.0)) * 1e6
        rows.append(
            CostSizingRow(
                verifier_type=label,
                target_rate_rps=target_rps,
                unit_capacity_rps=unit_rps,
                replicas=nodes,
                units_needed=nodes,
                hbm_or_ram_gib=nodes * 128.0,
                hourly_usd=hourly,
                cost_per_1m_verifications_usd=cost_1m,
            )
        )
    return rows


def run_bt_loss() -> None:
    print("=== 场景 1：Bradley-Terry 偏好损失、标签噪声与 ORM/PRM 信用分配 ===")
    print(f"{'Margin':>8} {'Noise%':>8} {'Loss':>10} {'|Grad|':>10} {'P(y_w>y_l)':>12}")
    print("-" * 52)
    for margin in (-2.0, 0.0, 1.0, 2.0, 4.0):
        for noise in (0.0, 0.20):
            pt = bradley_terry_loss(margin=margin, noise_rate=noise)
            print(
                f"{pt.margin:>8.1f} {pt.noise_rate * 100:>7.0f}% "
                f"{pt.loss:>10.4f} {pt.grad_mag:>10.4f} {pt.win_prob:>12.4f}"
            )
    print()
    print(f"{'推理步数 K':>10} {'ORM SNR':>10} {'PRM SNR':>10} {'PRM/ORM 增益':>14}")
    print("-" * 48)
    for k in (1, 4, 8, 16, 32, 64):
        row = orm_vs_prm_snr(k)
        print(f"{row.reasoning_steps:>10d} {row.orm_snr:>10.3f} {row.prm_snr:>10.3f} {row.snr_gain:>13.2f}x")
    print()


def run_hacking() -> None:
    print("=== 场景 2：Goodhart 过优化缩放律（代理 RM 规模 vs RLVR） ===")
    for name, alpha, beta in (
        ("1.5B RM", 1.30, 0.65),
        ("8B RM", 1.38, 0.58),
        ("70B RM", 1.48, 0.50),
    ):
        d_star, kl_star = peak_goodhart_kl(alpha, beta)
        peak_val = goodhart_gold_reward(d_star, alpha, beta)
        print(f"  {name:<8}: 最优 sqrt(KL)={d_star:.2f}, 最优 KL={kl_star:.2f}, 峰值真实奖励={peak_val:.3f}")
    print()
    print(f"{'sqrt(KL)':>8} {'KL':>8} {'Proxy':>8} {'Gold-1.5B':>10} {'Gold-8B':>10} {'Gold-70B':>10} {'RLVR':>8}")
    print("-" * 68)
    for r in simulate_goodhart_sweep():
        print(
            f"{r.kl_sqrt:>8.2f} {r.kl_div:>8.2f} {r.proxy_reward:>8.2f} "
            f"{r.gold_1_5b:>10.3f} {r.gold_8b:>10.3f} {r.gold_70b:>10.3f} {r.gold_rlvr:>8.3f}"
        )
    print()


def run_sandbox() -> None:
    print("=== 场景 3：RLVR 沙箱队列与长尾超时气泡（单步 4,096 条 Rollout，生成耗时 18.0s） ===")
    configs = [
        ("数学规则+SymPy (64c)", 4096, 64, 4.0, 0.05, 180.0, 2.0, 0.005),
        ("代码暖池 τ=5s (256c)", 4096, 256, 320.0, 0.08, 1800.0, 5.0, 0.02),
        ("代码暖池 τ=15s (256c)", 4096, 256, 320.0, 0.08, 1800.0, 15.0, 0.05),
        ("代码冷启动 τ=15s (128c)", 4096, 128, 950.0, 0.10, 3200.0, 15.0, 0.05),
        ("代码暖池扩容 τ=5s (512c)", 4096, 512, 320.0, 0.08, 1800.0, 5.0, 0.02),
    ]
    print(f"{'配置':<24} {'P50(ms)':>8} {'P99(ms)':>9} {'Makespan(s)':>12} {'CPU利用率':>10} {'GPU气泡%':>9}")
    print("-" * 78)
    for cfg in configs:
        res = simulate_sandbox_queue(*cfg)
        print(
            f"{res.name:<24} {res.p50_ms:>8.1f} {res.p99_ms:>9.1f} "
            f"{res.makespan_s:>12.2f} {res.worker_util * 100:>9.1f}% {res.gpu_bubble_pct:>8.1f}%"
        )
    print()


def run_throughput() -> None:
    print("=== 场景 4：GPU 标量 RM vs CPU RLVR 判定集群配比与成本（目标 256 条/秒，序列 3072） ===")
    print(f"{'判定器方案':<36} {'单副本RPS':>10} {'副本数':>6} {'总GPU/节点':>10} {'显存/内存GiB':>12} {'$/小时':>8} {'$/百万条':>9}")
    print("-" * 99)
    for r in simulate_throughput_cost():
        print(
            f"{r.verifier_type:<36} {r.unit_capacity_rps:>10.2f} {r.replicas:>6d} "
            f"{r.units_needed:>10d} {r.hbm_or_ram_gib:>12.1f} {r.hourly_usd:>8.2f} {r.cost_per_1m_verifications_usd:>9.2f}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-05 Reward Model & RLVR Verifier Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "bt-loss", "hacking", "sandbox", "throughput"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "bt-loss"):
        run_bt_loss()
    if args.scenario in ("all", "hacking"):
        run_hacking()
    if args.scenario in ("all", "sandbox"):
        run_sandbox()
    if args.scenario in ("all", "throughput"):
        run_throughput()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
