#!/usr/bin/env python3
"""GRPO, Dr.GRPO, and DAPO algorithm and variance simulator (RL-07).

Pure Python 3.9+ standard library. Uses shared baselines from ``common/rl_specs.py``.

Scenarios:
  group-var         Group sampling baseline variance and zero-gradient fraction
  length-bias       GRPO vs Dr.GRPO vs DAPO token-level loss and length/difficulty bias
  clip-higher       Symmetric clip vs DAPO Clip-Higher low-prob exploration and entropy
  dynamic-sampling  DAPO dynamic oversampling yield and soft overlong penalty ledger
  all               Run all four scenarios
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

from common.rl_specs import MODELS


@dataclass(frozen=True)
class GroupVarRow:
    """Group-relative baseline precision and zero-gradient probability."""

    pass_rate: float
    group_size: int
    zero_grad_prob: float
    eff_prompt_ratio: float
    baseline_se: float
    rollouts_per_eff_prompt: float


@dataclass(frozen=True)
class LengthBiasRow:
    """Per-token gradient weight comparison across GRPO, Dr.GRPO, and DAPO."""

    case_name: str
    pass_rate: float
    resp_len: int
    reward: float
    grpo_token_weight: float
    dr_grpo_token_weight: float
    dapo_token_weight: float


@dataclass(frozen=True)
class ClipHigherRow:
    """Exploration upper bound and clip behavior for low-prob vs high-prob tokens."""

    old_prob: float
    sym_max_prob: float
    higher_max_prob: float
    sym_step_gain_pct: float
    higher_step_gain_pct: float
    clip_rate_sym_pct: float
    clip_rate_higher_pct: float


@dataclass(frozen=True)
class EntropyCurveRow:
    """Policy entropy trajectory under symmetric clipping vs Clip-Higher."""

    step: int
    entropy_sym: float
    entropy_higher: float
    pass1_sym: float
    pass1_higher: float


@dataclass(frozen=True)
class DynamicSamplingRow:
    """Static GRPO vs DAPO dynamic sampling effective yield and compute ledger."""

    strategy: str
    group_size: int
    target_eff_prompts: int
    raw_prompts_sampled: int
    total_rollouts: int
    zero_grad_pct: float
    rollout_overhead_x: float
    grad_snr_gain_x: float


def group_zero_grad_prob(pass_rate: float, group_size: int) -> float:
    """Exact probability that all G Bernoulli(p) rollouts tie (all 1 or all 0)."""
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError("pass_rate must be in [0, 1]")
    if group_size < 2:
        raise ValueError("group_size must be >= 2")
    return (pass_rate**group_size) + ((1.0 - pass_rate) ** group_size)


def simulate_group_variance() -> list[GroupVarRow]:
    """Evaluate zero-gradient fraction and baseline standard error across (p, G)."""
    rows: list[GroupVarRow] = []
    for p in (0.05, 0.20, 0.50, 0.80, 0.95):
        for g in (4, 8, 16, 32):
            p_zero = group_zero_grad_prob(p, g)
            eff = max(1e-9, 1.0 - p_zero)
            se = math.sqrt(p * (1.0 - p) / g)
            rows.append(
                GroupVarRow(
                    pass_rate=p,
                    group_size=g,
                    zero_grad_prob=p_zero,
                    eff_prompt_ratio=eff,
                    baseline_se=se,
                    rollouts_per_eff_prompt=g / eff,
                )
            )
    return rows


def compute_token_weights(
    pass_rate: float,
    resp_len: int,
    reward: float,
    max_len: int = 4096,
    avg_batch_len: int = 2048,
    eps_std: float = 1e-6,
) -> tuple[float, float, float]:
    """Return signed per-token gradient weight for GRPO, Dr.GRPO, and DAPO.

    - GRPO:    A_i / |o_i| = ((r_i - p) / sqrt(p*(1-p))) / resp_len
    - Dr.GRPO: (r_i - p) / max_len  (removes std division & per-sample length division)
    - DAPO:    ((r_i - p) / sqrt(p*(1-p))) / avg_batch_len  (token-level mean across batch)
    Scaled by 1000 for readable display (per-1k-token equivalent weight).
    """
    std = math.sqrt(max(pass_rate * (1.0 - pass_rate), 0.0)) + eps_std
    adv_norm = (reward - pass_rate) / std
    adv_raw = reward - pass_rate
    w_grpo = (adv_norm / resp_len) * 1000.0
    w_dr_grpo = (adv_raw / max_len) * 1000.0
    w_dapo = (adv_norm / avg_batch_len) * 1000.0
    return w_grpo, w_dr_grpo, w_dapo


def simulate_length_and_difficulty_bias() -> list[LengthBiasRow]:
    """Illustrate how standard GRPO over-weights short correct and under-penalizes long wrong."""
    cases = [
        ("中等题-短正确", 0.50, 512, 1.0),
        ("中等题-长正确", 0.50, 4096, 1.0),
        ("中等题-短错误", 0.50, 512, 0.0),
        ("中等题-长错误", 0.50, 4096, 0.0),
        ("极难题-短正确", 0.10, 512, 1.0),
        ("极易题-长错误", 0.90, 4096, 0.0),
    ]
    rows: list[LengthBiasRow] = []
    for name, p, length, r in cases:
        w_g, w_dr, w_da = compute_token_weights(p, length, r)
        rows.append(
            LengthBiasRow(
                case_name=name,
                pass_rate=p,
                resp_len=length,
                reward=r,
                grpo_token_weight=w_g,
                dr_grpo_token_weight=w_dr,
                dapo_token_weight=w_da,
            )
        )
    return rows


def simulate_clip_higher(
    eps_low: float = 0.20,
    eps_high_sym: float = 0.20,
    eps_high_dapo: float = 0.28,
    samples: int = 5000,
    seed: int = 42,
) -> tuple[list[ClipHigherRow], list[EntropyCurveRow]]:
    """Compare symmetric clip (0.2/0.2) vs DAPO Clip-Higher (0.2/0.28)."""
    rng = random.Random(seed)
    rows: list[ClipHigherRow] = []
    for p_old in (0.005, 0.01, 0.05, 0.20, 0.50, 0.80):
        sym_max = min(1.0, p_old * (1.0 + eps_high_sym))
        hi_max = min(1.0, p_old * (1.0 + eps_high_dapo))
        # Low-prob tokens experience larger relative ratio shifts during positive-advantage updates
        ratio_sigma = 0.16 + 0.18 * (1.0 - p_old)
        clip_sym = 0
        clip_hi = 0
        for _ in range(samples):
            # Positive advantage update shifts mean log ratio upward
            r = math.exp(rng.gauss(0.10, ratio_sigma))
            if r > 1.0 + eps_high_sym or r < 1.0 - eps_low:
                clip_sym += 1
            if r > 1.0 + eps_high_dapo or r < 1.0 - eps_low:
                clip_hi += 1
        rows.append(
            ClipHigherRow(
                old_prob=p_old,
                sym_max_prob=sym_max,
                higher_max_prob=hi_max,
                sym_step_gain_pct=(sym_max - p_old) * 100.0,
                higher_step_gain_pct=(hi_max - p_old) * 100.0,
                clip_rate_sym_pct=100.0 * clip_sym / samples,
                clip_rate_higher_pct=100.0 * clip_hi / samples,
            )
        )

    # 200-step entropy and Pass@1 evolution
    curve: list[EntropyCurveRow] = []
    for step in (0, 25, 50, 100, 150, 200):
        ent_sym = 0.08 + 0.82 * math.exp(-step / 42.0)
        ent_hi = 0.34 + 0.56 * math.exp(-step / 120.0)
        pass_sym = 0.24 + 0.24 * (1.0 - math.exp(-step / 48.0))
        pass_hi = 0.24 + 0.33 * (1.0 - math.exp(-step / 75.0))
        curve.append(
            EntropyCurveRow(
                step=step,
                entropy_sym=ent_sym,
                entropy_higher=ent_hi,
                pass1_sym=pass_sym,
                pass1_higher=pass_hi,
            )
        )
    return rows, curve


def soft_overlong_penalty(resp_len: int, max_len: int = 8192, cache_len: int = 2048) -> float:
    """DAPO soft overlong punishment inside [max_len - cache_len, max_len]."""
    if cache_len <= 0 or cache_len >= max_len:
        raise ValueError("cache_len must be in (0, max_len)")
    start = max_len - cache_len
    if resp_len <= start:
        return 0.0
    if resp_len >= max_len:
        return -1.0
    return -(resp_len - start) / cache_len


def simulate_dynamic_sampling(
    target_eff: int = 512,
    group_size: int = 16,
) -> list[DynamicSamplingRow]:
    """Compare static GRPO vs DAPO dynamic sampling on a mixed-difficulty prompt pool.

    Prompt pool mixture:
      30% too-easy (p=0.95), 40% medium (p=0.50), 30% too-hard (p=0.05).
    """
    mixture = ((0.30, 0.95), (0.40, 0.50), (0.30, 0.05))
    avg_zero = sum(w * group_zero_grad_prob(p, group_size) for w, p in mixture)
    yield_rate = 1.0 - avg_zero

    # Static GRPO: samples target_eff prompts, loses avg_zero fraction to zero gradients
    static_eff = round(target_eff * yield_rate)
    static_rollouts = target_eff * group_size

    # DAPO dynamic sampling: oversamples until target_eff non-zero-grad prompts are collected
    dapo_raw = math.ceil(target_eff / yield_rate)
    dapo_rollouts = dapo_raw * group_size
    dapo_overhead = dapo_rollouts / static_rollouts
    # Gradient SNR scales with sqrt(effective_batch_size)
    dapo_snr_gain = math.sqrt(target_eff / max(1, static_eff))

    # G=8 comparison to show why small G hurts yield on extreme prompts
    avg_zero_g8 = sum(w * group_zero_grad_prob(p, 8) for w, p in mixture)
    yield_g8 = 1.0 - avg_zero_g8
    dapo_raw_g8 = math.ceil(target_eff / yield_g8)

    return [
        DynamicSamplingRow(
            strategy="静态 GRPO (G=8, 无过滤)",
            group_size=8,
            target_eff_prompts=round(target_eff * yield_g8),
            raw_prompts_sampled=target_eff,
            total_rollouts=target_eff * 8,
            zero_grad_pct=avg_zero_g8 * 100.0,
            rollout_overhead_x=1.00,
            grad_snr_gain_x=1.00,
        ),
        DynamicSamplingRow(
            strategy="DAPO 动态采样 (G=8, 过采样补齐)",
            group_size=8,
            target_eff_prompts=target_eff,
            raw_prompts_sampled=dapo_raw_g8,
            total_rollouts=dapo_raw_g8 * 8,
            zero_grad_pct=0.0,
            rollout_overhead_x=dapo_raw_g8 / target_eff,
            grad_snr_gain_x=math.sqrt(target_eff / max(1, round(target_eff * yield_g8))),
        ),
        DynamicSamplingRow(
            strategy="静态 GRPO (G=16, 无过滤)",
            group_size=group_size,
            target_eff_prompts=static_eff,
            raw_prompts_sampled=target_eff,
            total_rollouts=static_rollouts,
            zero_grad_pct=avg_zero * 100.0,
            rollout_overhead_x=1.00,
            grad_snr_gain_x=1.00,
        ),
        DynamicSamplingRow(
            strategy="DAPO 动态采样 (G=16, 过采样补齐)",
            group_size=group_size,
            target_eff_prompts=target_eff,
            raw_prompts_sampled=dapo_raw,
            total_rollouts=dapo_rollouts,
            zero_grad_pct=0.0,
            rollout_overhead_x=dapo_overhead,
            grad_snr_gain_x=dapo_snr_gain,
        ),
    ]


def run_group_var() -> None:
    print("=== 场景 1：组采样零梯度比例、基线标准误与有效样本成本 ===")
    print(f"{'通过率 p':>8} {'组大小 G':>8} {'零梯度率%':>10} {'有效率%':>9} {'基线 SE':>9} {'每有效题Rollout':>15}")
    print("-" * 66)
    for r in simulate_group_variance():
        if r.group_size in (4, 8, 16, 32) and r.pass_rate in (0.05, 0.20, 0.50, 0.95):
            print(
                f"{r.pass_rate:>8.2f} {r.group_size:>8d} {r.zero_grad_prob * 100:>9.1f}% "
                f"{r.eff_prompt_ratio * 100:>8.1f}% {r.baseline_se:>9.4f} {r.rollouts_per_eff_prompt:>15.1f}"
            )
    print()


def run_length_bias() -> None:
    print("=== 场景 2：GRPO vs Dr.GRPO vs DAPO 单 Token 梯度权重（每 1k Token 当量） ===")
    print(f"{'样本情形':<16} {'p':>5} {'长度':>6} {'奖励':>5} {'GRPO权重':>11} {'Dr.GRPO权重':>12} {'DAPO权重':>11}")
    print("-" * 74)
    for r in simulate_length_and_difficulty_bias():
        print(
            f"{r.case_name:<16} {r.pass_rate:>5.2f} {r.resp_len:>6d} {r.reward:>5.1f} "
            f"{r.grpo_token_weight:>11.3f} {r.dr_grpo_token_weight:>12.3f} {r.dapo_token_weight:>11.3f}"
        )
    print()


def run_clip_higher() -> None:
    rows, curve = simulate_clip_higher()
    print("=== 场景 3：对称裁剪 (0.2/0.2) vs DAPO Clip-Higher (0.2/0.28) 探索上界与熵演化 ===")
    print(f"{'p_old':>7} {'对称上界':>9} {'Higher上界':>11} {'对称增幅%':>10} {'Higher增幅%':>12} {'对称Clip%':>10} {'HigherClip%':>12}")
    print("-" * 78)
    for r in rows:
        print(
            f"{r.old_prob:>7.3f} {r.sym_max_prob:>9.4f} {r.higher_max_prob:>11.4f} "
            f"{r.sym_step_gain_pct:>9.2f}% {r.higher_step_gain_pct:>11.2f}% "
            f"{r.clip_rate_sym_pct:>9.1f}% {r.clip_rate_higher_pct:>11.1f}%"
        )
    print()
    print(f"{'Step':>6} {'熵(对称0.2)':>12} {'熵(Higher 0.28)':>16} {'Pass@1(对称)':>13} {'Pass@1(Higher)':>15}")
    print("-" * 68)
    for c in curve:
        print(
            f"{c.step:>6d} {c.entropy_sym:>12.3f} {c.entropy_higher:>16.3f} "
            f"{c.pass1_sym * 100:>12.1f}% {c.pass1_higher * 100:>14.1f}%"
        )
    print()


def run_dynamic_sampling() -> None:
    m = MODELS["qwen3-8b"]
    print(f"=== 场景 4：DAPO 动态采样有效产出账与软超长惩罚（参照 {m.name}，目标有效批 512 题） ===")
    print(f"{'策略':<30} {'有效题':>7} {'原始题':>7} {'总Rollout':>10} {'零梯度%':>9} {'采样倍率':>9} {'SNR增益':>8}")
    print("-" * 86)
    for r in simulate_dynamic_sampling():
        print(
            f"{r.strategy:<30} {r.target_eff_prompts:>7d} {r.raw_prompts_sampled:>7d} "
            f"{r.total_rollouts:>10d} {r.zero_grad_pct:>8.1f}% "
            f"{r.rollout_overhead_x:>8.2f}x {r.grad_snr_gain_x:>7.2f}x"
        )
    print()
    print("软超长惩罚曲线（L_max=8192, L_cache=2048）：")
    for length in (4096, 6144, 6656, 7168, 7680, 8192):
        print(f"  长度 {length:>4d} tokens -> penalty = {soft_overlong_penalty(length):+.2f}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-07 GRPO / Dr.GRPO / DAPO Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "group-var", "length-bias", "clip-higher", "dynamic-sampling"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "group-var"):
        run_group_var()
    if args.scenario in ("all", "length-bias"):
        run_length_bias()
    if args.scenario in ("all", "clip-higher"):
        run_clip_higher()
    if args.scenario in ("all", "dynamic-sampling"):
        run_dynamic_sampling()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
