#!/usr/bin/env python3
"""PPO clipping, GAE bias-variance, KL estimator, and 4-model HBM simulator (RL-06).

Pure Python 3.9+ standard library. Imports shared baselines from ``common/rl_specs.py``.

Scenarios:
  clip     PPO clipped surrogate objective, clip fraction, and multi-epoch drift
  gae      GAE(gamma, lambda) credit retention and bias-variance over long CoT
  kl-ctrl  Schulman k1/k2/k3 KL estimators and Critic cold-start warmup dynamics
  memory   PPO four-model (Actor+Critic+Ref+RM) ZeRO-3 static HBM ledger
  all      Run all four scenarios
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

from common.rl_specs import GIB, GPUS, MODELS, adamw_state_bytes_per_param


@dataclass(frozen=True)
class ClipPoint:
    """PPO surrogate objective value and gradient gate at a given ratio."""

    ratio: float
    advantage: float
    eps: float
    unclipped: float
    clipped: float
    objective: float
    grad_active: bool


@dataclass(frozen=True)
class EpochDriftRow:
    """Multi-epoch PPO mini-batch update drift statistics."""

    epochs: int
    mean_abs_log_ratio: float
    approx_kl: float
    clip_fraction: float
    eff_grad_fraction: float


@dataclass(frozen=True)
class GaeRow:
    """GAE(gamma, lambda) credit retention and MSE over long reasoning chains."""

    gamma: float
    lam: float
    horizon: int
    early_credit_weight: float
    bias_sq: float
    variance: float
    mse: float


@dataclass(frozen=True)
class KlEstimatorRow:
    """Comparison of Schulman k1, k2, k3 KL estimators under log-ratio shift."""

    true_kl: float
    k1_mean: float
    k1_std: float
    k2_mean: float
    k2_std: float
    k3_mean: float
    k3_std: float


@dataclass(frozen=True)
class WarmupRow:
    """Critic cold-start vs warmup step-by-step explained variance and entropy."""

    step: int
    ev_no_warmup: float
    ev_warmup_20: float
    entropy_no_warmup: float
    entropy_warmup_20: float


@dataclass(frozen=True)
class PpoMemoryRow:
    """Per-GPU static HBM budget for 4-model PPO vs Critic-free RLVR."""

    model_name: str
    world_size: int
    ppo_4model_gib: float
    ppo_rlvr_3model_gib: float
    grpo_2model_gib: float
    h100_headroom_ppo_gib: float
    h200_headroom_ppo_gib: float


def ppo_surrogate(ratio: float, advantage: float, eps: float = 0.2) -> ClipPoint:
    """Evaluate PPO clipped surrogate objective and whether gradient passes through."""
    if ratio <= 0.0:
        raise ValueError("ratio must be > 0")
    if eps <= 0.0:
        raise ValueError("eps must be > 0")
    unclipped = ratio * advantage
    clipped_ratio = min(max(ratio, 1.0 - eps), 1.0 + eps)
    clipped = clipped_ratio * advantage
    objective = min(unclipped, clipped)
    # Gradient w.r.t. ratio is active iff the unclipped branch strictly wins
    if advantage > 0.0:
        grad_active = ratio <= 1.0 + eps
    elif advantage < 0.0:
        grad_active = ratio >= 1.0 - eps
    else:
        grad_active = False
    return ClipPoint(
        ratio=ratio,
        advantage=advantage,
        eps=eps,
        unclipped=unclipped,
        clipped=clipped,
        objective=objective,
        grad_active=grad_active,
    )


def simulate_epoch_drift(
    eps: float = 0.2,
    per_epoch_step_std: float = 0.09,
    samples: int = 4000,
    seed: int = 42,
) -> list[EpochDriftRow]:
    """Simulate ratio dispersion across PPO optimization epochs on the same rollout batch."""
    rng = random.Random(seed)
    rows: list[EpochDriftRow] = []
    for epochs in (1, 2, 4, 8):
        sigma = per_epoch_step_std * math.sqrt(epochs)
        log_ratios = [rng.gauss(0.0, sigma) for _ in range(samples)]
        clipped_cnt = 0
        active_cnt = 0
        kl_sum = 0.0
        abs_sum = 0.0
        for i, lr in enumerate(log_ratios):
            r = math.exp(lr)
            adv = 1.0 if (i % 2 == 0) else -1.0
            pt = ppo_surrogate(r, adv, eps)
            if abs(r - 1.0) > eps:
                clipped_cnt += 1
            if pt.grad_active:
                active_cnt += 1
            kl_sum += 0.5 * lr * lr
            abs_sum += abs(lr)
        rows.append(
            EpochDriftRow(
                epochs=epochs,
                mean_abs_log_ratio=abs_sum / samples,
                approx_kl=kl_sum / samples,
                clip_fraction=clipped_cnt / samples,
                eff_grad_fraction=active_cnt / samples,
            )
        )
    return rows


def compute_gae(
    rewards: list[float],
    values: list[float],
    gamma: float = 1.0,
    lam: float = 0.95,
    last_value: float = 0.0,
) -> list[float]:
    """Exact reverse-order Generalized Advantage Estimation."""
    t_len = len(rewards)
    if len(values) != t_len:
        raise ValueError("rewards and values must have identical length")
    advantages = [0.0] * t_len
    gae = 0.0
    for t in range(t_len - 1, -1, -1):
        next_val = last_value if t == t_len - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages


def simulate_gae_tradeoff(
    horizon: int = 512,
    critic_bias: float = 0.35,
    critic_noise_std: float = 0.25,
    mc_return_std: float = 0.95,
) -> list[GaeRow]:
    """Analytically evaluate GAE(gamma, lambda) early-token credit retention and MSE."""
    rows: list[GaeRow] = []
    for gamma, lam in (
        (0.99, 0.95),
        (1.00, 0.00),
        (1.00, 0.80),
        (1.00, 0.95),
        (1.00, 0.99),
        (1.00, 1.00),
    ):
        gl = gamma * lam
        early_w = gl ** (horizon - 1) if gl > 0.0 else 0.0
        # Bias shrinks as (1 - gl) decreases toward MC (lam=1, gamma=1)
        # At gamma < 1, discounting introduces structural horizon bias (1 - gamma^H)
        discount_bias = 1.0 - (gamma ** (horizon // 4))
        bootstrap_bias = critic_bias * (1.0 - lam)
        total_bias = discount_bias + bootstrap_bias
        # Variance interpolates smoothly between 1-step TD critic noise and full MC variance
        eff_horizon = (1.0 - gl**horizon) / (1.0 - gl) if gl < 1.0 else float(horizon)
        mc_fraction = min(1.0, eff_horizon / horizon)
        var = (1.0 - mc_fraction) * (critic_noise_std**2) + mc_fraction * (mc_return_std**2)
        rows.append(
            GaeRow(
                gamma=gamma,
                lam=lam,
                horizon=horizon,
                early_credit_weight=early_w,
                bias_sq=total_bias**2,
                variance=var,
                mse=total_bias**2 + var,
            )
        )
    return rows


def simulate_kl_estimators(
    sigmas: tuple[float, ...] = (0.10, 0.25, 0.50, 0.80),
    samples: int = 8000,
    seed: int = 42,
) -> list[KlEstimatorRow]:
    """Compare Schulman k1, k2, k3 estimators for log-normal ratio rho = pi_ref / pi_theta.

    When log(rho) ~ N(-0.5*s^2, s^2), E[rho] = 1 and exact D_KL(pi_theta || pi_ref) = 0.5*s^2.
    """
    rng = random.Random(seed)
    rows: list[KlEstimatorRow] = []
    for s in sigmas:
        true_kl = 0.5 * s * s
        k1_vals: list[float] = []
        k2_vals: list[float] = []
        k3_vals: list[float] = []
        mu = -0.5 * s * s
        for _ in range(samples):
            log_rho = rng.gauss(mu, s)
            rho = math.exp(log_rho)
            k1_vals.append(-log_rho)
            k2_vals.append(0.5 * log_rho * log_rho)
            k3_vals.append((rho - 1.0) - log_rho)

        def _mean_std(xs: list[float]) -> tuple[float, float]:
            mean = sum(xs) / len(xs)
            var = sum((x - mean) ** 2 for x in xs) / len(xs)
            return mean, math.sqrt(var)

        k1_m, k1_s = _mean_std(k1_vals)
        k2_m, k2_s = _mean_std(k2_vals)
        k3_m, k3_s = _mean_std(k3_vals)
        rows.append(
            KlEstimatorRow(
                true_kl=true_kl,
                k1_mean=k1_m,
                k1_std=k1_s,
                k2_mean=k2_m,
                k2_std=k2_s,
                k3_mean=k3_m,
                k3_std=k3_s,
            )
        )
    return rows


def simulate_critic_warmup() -> list[WarmupRow]:
    """Compare Critic explained variance and policy entropy with/without 20-step warmup."""
    rows: list[WarmupRow] = []
    for step in (1, 5, 10, 20, 40, 80, 120):
        # Without warmup: uncalibrated Critic starts at EV=-0.35, corrupts early policy updates
        ev_cold = 0.72 - 1.07 * math.exp(-step / 38.0)
        ent_cold = 0.14 + 0.76 * math.exp(-step / 26.0)
        # With 20-step Critic warmup (Actor frozen for steps 1..20): EV reaches 0.62 before Actor moves
        ev_warm = 0.84 - 0.90 * math.exp(-step / 14.0)
        ent_warm = 0.90 if step <= 20 else 0.42 + 0.48 * math.exp(-(step - 20) / 55.0)
        rows.append(
            WarmupRow(
                step=step,
                ev_no_warmup=ev_cold,
                ev_warmup_20=ev_warm,
                entropy_no_warmup=ent_cold,
                entropy_warmup_20=ent_warm,
            )
        )
    return rows


def simulate_ppo_memory_ledger() -> list[PpoMemoryRow]:
    """Compute per-GPU static HBM (ZeRO-3) for 4-model PPO vs 3-model PPO-RLVR vs 2-model GRPO."""
    h100 = GPUS["h100-80g"].hbm_gib
    h200 = GPUS["h200-141g"].hbm_gib
    rows: list[PpoMemoryRow] = []
    configs = (
        ("qwen3-8b", 8),
        ("qwen3.8-27b", 8),
        ("qwen3.8-27b", 32),
        ("llama3-70b", 32),
        ("llama3-70b", 64),
    )
    for key, ws in configs:
        m = MODELS[key]
        # Trainable model (Actor or Critic): 16 B/param sharded across world_size under ZeRO-3
        train_bpp = adamw_state_bytes_per_param(zero_stage=3, world_size=ws)
        # Inference-only frozen model (Ref or RM): 2 B/param sharded across world_size
        infer_bpp = 2.0 / ws
        # Static bytes per GPU
        ppo_4 = m.params_b * 1e9 * (2.0 * train_bpp + 2.0 * infer_bpp) / GIB
        ppo_3 = m.params_b * 1e9 * (2.0 * train_bpp + 1.0 * infer_bpp) / GIB
        grpo_2 = m.params_b * 1e9 * (1.0 * train_bpp + 1.0 * infer_bpp) / GIB
        rows.append(
            PpoMemoryRow(
                model_name=m.name,
                world_size=ws,
                ppo_4model_gib=ppo_4,
                ppo_rlvr_3model_gib=ppo_3,
                grpo_2model_gib=grpo_2,
                h100_headroom_ppo_gib=h100 - ppo_4,
                h200_headroom_ppo_gib=h200 - ppo_4,
            )
        )
    return rows


def run_clip() -> None:
    print("=== 场景 1：PPO 裁剪目标双侧截断与多 Epoch 漂移 ===")
    print(f"{'Ratio':>7} {'Adv':>6} {'Unclipped':>10} {'Clipped':>10} {'L_CLIP':>10} {'梯度激活':>8}")
    print("-" * 58)
    for adv in (1.0, -1.0):
        for r in (0.65, 0.80, 1.00, 1.20, 1.40):
            pt = ppo_surrogate(r, adv, eps=0.2)
            print(
                f"{pt.ratio:>7.2f} {pt.advantage:>6.1f} {pt.unclipped:>10.3f} "
                f"{pt.clipped:>10.3f} {pt.objective:>10.3f} {('YES' if pt.grad_active else 'NO'):>8}"
            )
    print()
    print(f"{'Epochs':>7} {'E[|log r|]':>11} {'Approx KL':>11} {'Clip比例':>10} {'有效梯度比例':>12}")
    print("-" * 56)
    for row in simulate_epoch_drift():
        print(
            f"{row.epochs:>7d} {row.mean_abs_log_ratio:>11.4f} {row.approx_kl:>11.4f} "
            f"{row.clip_fraction * 100:>9.1f}% {row.eff_grad_fraction * 100:>11.1f}%"
        )
    print()


def run_gae() -> None:
    print("=== 场景 2：GAE(gamma, lambda) 长链信用保留与偏差-方差权衡（H=512） ===")
    print(f"{'gamma':>7} {'lambda':>7} {'首Token权重':>13} {'Bias^2':>10} {'Variance':>10} {'总MSE':>10}")
    print("-" * 64)
    for row in simulate_gae_tradeoff(horizon=512):
        print(
            f"{row.gamma:>7.2f} {row.lam:>7.2f} {row.early_credit_weight:>13.6f} "
            f"{row.bias_sq:>10.4f} {row.variance:>10.4f} {row.mse:>10.4f}"
        )
    print()


def run_kl_ctrl() -> None:
    print("=== 场景 3：Schulman KL 估计器方差对照与 Critic 预热效应 ===")
    print(f"{'True KL':>8} {'k1 Mean':>9} {'k1 Std':>8} {'k2 Mean':>9} {'k2 Std':>8} {'k3 Mean':>9} {'k3 Std':>8}")
    print("-" * 66)
    for r in simulate_kl_estimators():
        print(
            f"{r.true_kl:>8.4f} {r.k1_mean:>9.4f} {r.k1_std:>8.4f} "
            f"{r.k2_mean:>9.4f} {r.k2_std:>8.4f} {r.k3_mean:>9.4f} {r.k3_std:>8.4f}"
        )
    print()
    print(f"{'Step':>6} {'EV(冷启动)':>11} {'EV(20步预热)':>12} {'熵(冷启动)':>10} {'熵(20步预热)':>11}")
    print("-" * 56)
    for w in simulate_critic_warmup():
        print(
            f"{w.step:>6d} {w.ev_no_warmup:>11.3f} {w.ev_warmup_20:>12.3f} "
            f"{w.entropy_no_warmup:>10.3f} {w.entropy_warmup_20:>11.3f}"
        )
    print()


def run_memory() -> None:
    print("=== 场景 4：PPO 四模型 vs 三模型 vs GRPO 双模型单卡静态显存账（ZeRO-3） ===")
    print(f"{'模型':<14} {'卡数':>5} {'PPO-4模型(GiB)':>15} {'PPO-RLVR(GiB)':>14} {'GRPO-2模型(GiB)':>15} {'H100余量':>9} {'H200余量':>9}")
    print("-" * 88)
    for r in simulate_ppo_memory_ledger():
        print(
            f"{r.model_name:<14} {r.world_size:>5d} {r.ppo_4model_gib:>15.1f} "
            f"{r.ppo_rlvr_3model_gib:>14.1f} {r.grpo_2model_gib:>15.1f} "
            f"{r.h100_headroom_ppo_gib:>8.1f}G {r.h200_headroom_ppo_gib:>8.1f}G"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-06 PPO Clipping & GAE Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "clip", "gae", "kl-ctrl", "memory"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "clip"):
        run_clip()
    if args.scenario in ("all", "gae"):
        run_gae()
    if args.scenario in ("all", "kl-ctrl"):
        run_kl_ctrl()
    if args.scenario in ("all", "memory"):
        run_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
