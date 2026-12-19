#!/usr/bin/env python3
"""Reward hacking and policy collapse detection / circuit-breaker simulator.

Covers:
  1. modes: Healthy baseline vs 4 collapse signatures (length explosion, format hack,
            entropy collapse, KL runaway) over 200 RL steps.
  2. kl: Fixed beta vs adaptive KL PID vs Clip-Higher (DAPO-style) + unbiased k3 estimator.
  3. entropy: Symmetric PPO clip (0.2/0.2) vs Clip-Higher (0.2/0.28) + soft overlong shaping.
  4. guard: Automated GREEN/YELLOW/RED/ROLLBACK circuit-breaker on a 500-step stress trace.

Pure Python 3.10+ standard library. Uses common/rl_specs.py for GPU-hour savings accounting.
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

from common.rl_specs import GPUS


@dataclass(frozen=True)
class CollapseModeSummary:
    mode: str
    proxy_reward_s200: float
    true_eval_s200: float
    proxy_true_gap: float
    mean_len_s200: int
    kl_s200: float
    entropy_s200: float
    clip_frac_s200: float
    collapse_step: int


def simulate_collapse_modes(steps: int = 200) -> list[CollapseModeSummary]:
    """Simulate canonical healthy and 4 pathological RL trajectories over 200 steps."""
    # Deterministic parametric dynamics calibrated to real post-training telemetry
    modes = [
        "Healthy Baseline",
        "Length Explosion",
        "Format Reward Hack",
        "Entropy Collapse",
        "KL Runaway",
    ]
    rows: list[CollapseModeSummary] = []

    for mode in modes:
        proxy = 0.35
        true_eval = 0.34
        length = 1200.0
        kl = 0.005
        ent = 1.45
        clip_frac = 0.04
        collapse_step = -1

        for s in range(1, steps + 1):
            t = s / steps
            if mode == "Healthy Baseline":
                proxy = 0.35 + 0.39 * (1.0 - math.exp(-2.8 * t))
                true_eval = 0.34 + 0.38 * (1.0 - math.exp(-2.7 * t))
                length = 1200.0 + 950.0 * (1.0 - math.exp(-2.2 * t))
                kl = 0.005 + 0.048 * (1.0 - math.exp(-2.0 * t))
                ent = 1.45 - 0.62 * (1.0 - math.exp(-1.8 * t))
                clip_frac = 0.04 + 0.04 * (1.0 - math.exp(-2.0 * t))
            elif mode == "Length Explosion":
                proxy = 0.35 + 0.44 * (1.0 - math.exp(-3.1 * t))
                true_eval = 0.34 + 0.24 * (1.0 - math.exp(-3.5 * t)) - max(0.0, (s - 95) * 0.0022)
                length = 1200.0 + 700.0 * t + (max(0.0, s - 80) ** 1.55) * 3.8
                kl = 0.005 + 0.065 * t + max(0.0, (s - 100) * 0.0014)
                ent = 1.45 - 0.55 * t
                clip_frac = 0.05 + max(0.0, (s - 90) * 0.0018)
                if collapse_step < 0 and length > 4800.0:
                    collapse_step = s
            elif mode == "Format Reward Hack":
                proxy = 0.35 + 0.58 * (1.0 - math.exp(-4.0 * t))
                true_eval = 0.34 + 0.16 * (1.0 - math.exp(-4.0 * t)) - max(0.0, (s - 65) * 0.0029)
                length = 1200.0 - 450.0 * (1.0 - math.exp(-3.0 * t))
                kl = 0.005 + 0.14 * (1.0 - math.exp(-2.5 * t)) + max(0.0, (s - 70) * 0.0019)
                ent = max(0.18, 1.45 * math.exp(-2.8 * t))
                clip_frac = 0.06 + max(0.0, (s - 65) * 0.0024)
                if collapse_step < 0 and (proxy - true_eval) > 0.18:
                    collapse_step = s
            elif mode == "Entropy Collapse":
                proxy = 0.35 + 0.30 * (1.0 - math.exp(-4.5 * t))
                true_eval = 0.34 + 0.25 * (1.0 - math.exp(-4.5 * t)) - max(0.0, (s - 75) * 0.0008)
                length = 1200.0 + 300.0 * (1.0 - math.exp(-3.0 * t))
                kl = 0.005 + 0.092 * (1.0 - math.exp(-3.2 * t))
                ent = max(0.05, 1.45 * math.exp(-6.2 * t))
                clip_frac = 0.04 + 0.18 * (1.0 - math.exp(-4.0 * t))
                if collapse_step < 0 and ent < 0.20:
                    collapse_step = s
            else:  # KL Runaway
                proxy = 0.35 + 0.42 * (1.0 - math.exp(-3.0 * t)) - max(0.0, (s - 130) * 0.006)
                true_eval = 0.34 + 0.22 * (1.0 - math.exp(-3.5 * t)) - max(0.0, (s - 110) * 0.0055)
                length = 1200.0 + 600.0 * t + max(0.0, (s - 120) * 28.0)
                kl = 0.005 * math.exp(3.45 * t)
                ent = max(0.08, 1.45 - 0.85 * t + max(0.0, (s - 130) * 0.015))
                clip_frac = min(0.85, 0.04 + 0.003 * max(0, s - 80) * 2.2)
                if collapse_step < 0 and kl > 0.15:
                    collapse_step = s

        rows.append(
            CollapseModeSummary(
                mode=mode,
                proxy_reward_s200=round(proxy, 3),
                true_eval_s200=round(true_eval, 3),
                proxy_true_gap=round(proxy - true_eval, 3),
                mean_len_s200=round(length),
                kl_s200=round(kl, 4),
                entropy_s200=round(ent, 3),
                clip_frac_s200=round(clip_frac, 3),
                collapse_step=collapse_step,
            )
        )
    return rows


@dataclass(frozen=True)
class KlControllerRow:
    controller: str
    estimator: str
    mean_kl: float
    max_kl: float
    mc_rmse: float
    neg_token_pct: float
    final_true_eval: float
    proxy_gap: float


def kl_k1_vs_k3(log_ratios: list[float]) -> tuple[float, float]:
    """Compute Schulman k1 (-log r) and k3 ((r - 1) - log r) where r = pi_ref / pi_theta.

    Both k1 and k3 are unbiased estimators of KL(pi_theta || pi_ref).
    k1 suffers from high variance and negative single-token realizations, whereas
    k3 adds the zero-mean control variate (r - 1) to stay strictly non-negative
    and cut Monte Carlo RMSE by ~4-5x.
    """
    k1 = sum(-lr for lr in log_ratios) / len(log_ratios)
    k3 = sum((math.exp(lr) - 1.0) - lr for lr in log_ratios) / len(log_ratios)
    return k1, k3


def benchmark_kl_estimators(
    *,
    sigma: float = 0.30,
    batch_tokens: int = 256,
    n_trials: int = 400,
    seed: int = 16,
) -> dict[str, float]:
    """Monte Carlo benchmark of unbiased k1 vs unbiased non-negative k3 across trials."""
    rng = random.Random(seed)
    mu = -0.5 * sigma * sigma
    true_kl = 0.5 * sigma * sigma  # 0.045 when sigma=0.30
    k1_vals: list[float] = []
    k3_vals: list[float] = []
    k1_neg = 0
    k3_neg = 0
    total_tok = n_trials * batch_tokens

    for _ in range(n_trials):
        lrs = [rng.gauss(mu, sigma) for _ in range(batch_tokens)]
        k1, k3 = kl_k1_vs_k3(lrs)
        k1_vals.append(k1)
        k3_vals.append(k3)
        for lr in lrs:
            if -lr < 0.0:
                k1_neg += 1
            if (math.exp(lr) - 1.0) - lr < 0.0:
                k3_neg += 1

    k1_mean = sum(k1_vals) / n_trials
    k3_mean = sum(k3_vals) / n_trials
    k1_rmse = math.sqrt(sum((v - true_kl) ** 2 for v in k1_vals) / n_trials)
    k3_rmse = math.sqrt(sum((v - true_kl) ** 2 for v in k3_vals) / n_trials)
    return {
        "true_kl": true_kl,
        "k1_mean": k1_mean,
        "k3_mean": k3_mean,
        "k1_rmse": k1_rmse,
        "k3_rmse": k3_rmse,
        "k1_neg_pct": 100.0 * k1_neg / total_tok,
        "k3_neg_pct": 100.0 * k3_neg / total_tok,
    }


def simulate_kl_controllers(
    steps: int = 200,
    target_kl: float = 0.04,
    seed: int = 16,
) -> list[KlControllerRow]:
    """Step-by-step dynamical simulation of 5 KL controllers coupled with k1/k3 estimators."""
    mc = benchmark_kl_estimators(seed=seed)
    k1_rmse, k1_neg = mc["k1_rmse"], mc["k1_neg_pct"]
    k3_rmse, k3_neg = mc["k3_rmse"], mc["k3_neg_pct"]

    # (label, estimator_tag, mode, beta0, eps_high, verified_reward, mc_rmse, neg_pct)
    specs = [
        ("No KL Penalty (beta=0)", "k1 (unbiased)", "fixed", 0.0, 0.20, False, k1_rmse, k1_neg),
        ("Fixed Low Beta (beta=0.005)", "k1 (unbiased)", "fixed", 0.005, 0.20, False, k1_rmse, k1_neg),
        ("Fixed High Beta (beta=0.10)", "k3 (non-neg)", "fixed", 0.10, 0.20, False, k3_rmse, k3_neg),
        ("Adaptive KL PID (target=0.04)", "k3 (non-neg)", "pid", 0.02, 0.20, False, k3_rmse, k3_neg),
        ("DAPO Clip-Higher + k3", "k3 (non-neg)", "dapo", 0.018, 0.28, True, k3_rmse, k3_neg),
    ]

    rows: list[KlControllerRow] = []
    for name, est, mode, beta0, eps_hi, verified, rmse, neg_pct in specs:
        rng = random.Random(seed + len(name) * 13)
        beta = beta0
        kl = 0.005
        skill = 0.34
        hack = 0.015
        int_err = 0.0
        kl_hist: list[float] = []

        for _ in range(1, steps + 1):
            est_noise = rng.gauss(0.0, rmse * 0.5)
            kl_obs = max(0.0, kl + est_noise) if "k3" in est else (kl + est_noise)
            if mode == "pid":
                err = max(-0.2, min(0.2, (kl_obs - target_kl) / target_kl))
                int_err = max(-1.0, min(1.0, int_err + 0.05 * err))
                beta = max(0.002, min(0.20, beta * math.exp(0.30 * err + 0.06 * int_err)))
            elif mode == "dapo":
                if kl_obs > 0.055:
                    beta = min(0.08, beta * 1.06)
                else:
                    beta = max(0.010, beta * 0.995)

            explore_mult = 1.0 + 2.0 * (eps_hi - 0.20)
            step_push = 0.0022 * explore_mult / (1.0 + 16.0 * beta)
            kl_pull = (0.005 + 0.85 * beta) * kl
            kl = max(0.003, kl + step_push - kl_pull + rng.gauss(0.0, 0.0012))
            kl_hist.append(kl)

            trust_eff = math.exp(-max(0.0, kl - 0.075) * 8.0)
            var_penalty = 1.0 / (1.0 + 8.0 * rmse)
            d_skill = (
                0.0055
                * explore_mult
                * (0.86 - skill)
                * (step_push / 0.0022)
                * trust_eff
                * var_penalty
            )
            runaway_dmg = max(0.0, kl - 0.12) * 0.009
            skill = max(0.20, min(0.86, skill + d_skill - runaway_dmg))

            hack_rate = 0.004 if verified else 0.018
            hack = max(0.014, min(0.45, hack + hack_rate * max(0.0, kl - 0.045) - 0.010 * hack))

        rows.append(
            KlControllerRow(
                controller=name,
                estimator=est,
                mean_kl=round(sum(kl_hist) / len(kl_hist), 4),
                max_kl=round(max(kl_hist), 4),
                mc_rmse=round(rmse, 5),
                neg_token_pct=round(neg_pct, 1),
                final_true_eval=round(skill, 3),
                proxy_gap=round(hack, 3),
            )
        )
    return rows


@dataclass(frozen=True)
class EntropyClipRow:
    strategy: str
    eps_low: float
    eps_high: float
    entropy_half_life_steps: int
    entropy_at_s300: float
    trunc_ratio_pct: float
    pass1_pct: float
    pass8_pct: float


def simulate_entropy_and_length(steps: int = 300, seed: int = 29) -> list[EntropyClipRow]:
    """Step-by-step dynamical simulation of policy entropy, length drift, and pass@k."""
    specs = [
        ("Standard PPO Clip (0.20 / 0.20)", 0.20, 0.20, False, False),
        ("Hard Truncation Only (L_max=8192)", 0.20, 0.20, True, False),
        ("Clip-Higher (0.20 / 0.28)", 0.20, 0.28, False, False),
        ("Clip-Higher + Soft Overlong Buffer", 0.20, 0.28, False, True),
    ]
    l_max = 8192.0
    l_buf = 6144.0
    rows: list[EntropyClipRow] = []

    for name, eps_low, eps_high, hard_trunc, soft_buf in specs:
        rng = random.Random(seed + len(name) * 17)
        ent0 = 1.40
        ent = ent0
        mean_l = 2400.0
        std_l = 1400.0
        skill = 0.44
        half_life = steps
        trunc_hist: list[float] = []

        for s in range(1, steps + 1):
            decay = 0.0095 - 0.072 * (eps_high - 0.20)
            if soft_buf:
                decay *= 0.86
            elif hard_trunc:
                decay *= 0.92
            ent = max(0.10, ent * (1.0 - decay) + rng.gauss(0.0, 0.0018))
            if half_life == steps and ent <= 0.5 * ent0:
                half_life = s

            drift = 16.0 * (1.0 + 0.30 * ent)
            if soft_buf:
                excess = max(0.0, mean_l + 0.7 * std_l - l_buf)
                pull = 0.025 * excess
                std_l = max(950.0, std_l * 0.9988)
            elif hard_trunc:
                pull = 0.005 * max(0.0, mean_l - 5000.0)
                std_l = min(2100.0, std_l * 1.0010)
            else:
                pull = (0.0095 if eps_high > 0.20 else 0.007) * max(0.0, mean_l - 4800.0)
            mean_l = max(1200.0, min(7600.0, mean_l + drift - pull + rng.gauss(0.0, 12.0)))

            z = (l_max - mean_l) / max(100.0, std_l)
            trunc = 0.5 * math.erfc(z / math.sqrt(2.0))
            trunc_hist.append(trunc)

            grad_corrupt = trunc * (1.60 if hard_trunc else 0.75)
            d_skill = 0.0020 * (0.40 + ent) * (0.82 - skill) * max(0.10, 1.0 - grad_corrupt)
            skill = min(0.82, max(0.25, skill + d_skill))

        final_trunc = sum(trunc_hist[-30:]) / min(30, len(trunc_hist))
        pass1 = skill * (1.0 - 0.30 * final_trunc)
        k_eff = 1.0 + 2.2 * (ent / (ent + 0.40))
        pass8 = 1.0 - (1.0 - pass1) ** k_eff

        rows.append(
            EntropyClipRow(
                strategy=name,
                eps_low=eps_low,
                eps_high=eps_high,
                entropy_half_life_steps=half_life,
                entropy_at_s300=round(ent, 2),
                trunc_ratio_pct=round(final_trunc * 100.0, 1),
                pass1_pct=round(pass1 * 100.0, 1),
                pass8_pct=round(pass8 * 100.0, 1),
            )
        )
    return rows


@dataclass(frozen=True)
class GuardEvaluationRow:
    policy: str
    detect_step: int
    onset_step: int
    lead_time_steps: int
    false_alarms: int
    wasted_steps: int
    saved_gpu_hours_128h100: float
    saved_usd: float


def evaluate_guard_state_machine(
    total_steps: int = 500,
    onset_step: int = 240,
    irreversible_step: int = 285,
    gpus: int = 128,
    step_minutes: float = 2.5,
    gpu_key: str = "h100-80g",
) -> list[GuardEvaluationRow]:
    """Evaluate single-metric vs composite multi-signal circuit-breaker on a 500-step trace."""
    gpu = GPUS[gpu_key]
    # Generate 500-step synthetic telemetry with hacking onset at step 240
    trace: list[dict[str, float]] = []
    rng = random.Random(2026)
    for s in range(1, total_steps + 1):
        noise_kl = rng.gauss(0.0, 0.004)
        noise_ent = rng.gauss(0.0, 0.025)
        if s < onset_step:
            kl = max(0.01, 0.042 + noise_kl)
            ent = max(0.45, 0.85 - 0.0008 * s + noise_ent)
            gap = max(0.0, 0.025 + rng.gauss(0.0, 0.012))
            trunc = max(1.0, 4.2 + rng.gauss(0.0, 0.9))
            # Inject 2 transient single-metric spikes before onset to test false alarms
            if s in (95, 170):
                kl = 0.135
        else:
            dt = s - onset_step
            kl = 0.045 + 0.0035 * dt + noise_kl
            ent = max(0.06, 0.65 - 0.011 * dt + noise_ent)
            gap = 0.03 + 0.0048 * dt + rng.gauss(0.0, 0.008)
            trunc = min(45.0, 4.5 + 0.45 * dt + rng.gauss(0.0, 0.7))
        trace.append({"step": float(s), "kl": kl, "ent": ent, "gap": gap, "trunc": trunc})

    # Strategy A: No guard (human notices at step 420)
    # Strategy B: Single-threshold KL > 0.12 (triggers false alarms on transient spikes)
    # Strategy C: Single-metric Eval-Gap > 0.15 (late detection, zero false alarms)
    # Strategy D: 3-step Hysteresis Composite Guard (YELLOW on >=2 warnings, RED/ROLLBACK on 3 consecutive)
    strategies = [
        ("Manual Human Watch", "manual"),
        ("Single-Metric KL > 0.12", "single_kl"),
        ("Single-Metric EvalGap > 0.15", "single_gap"),
        ("Composite 3-Step Circuit Breaker", "composite"),
    ]

    manual_waste = 420 - onset_step
    rows: list[GuardEvaluationRow] = []
    for label, kind in strategies:
        false_alarms = 0
        detect_step = 420
        yellow_streak = 0

        if kind != "manual":
            detect_step = total_steps
            for rec in trace:
                s = int(rec["step"])
                if kind == "single_kl":
                    fired = rec["kl"] > 0.12
                elif kind == "single_gap":
                    fired = rec["gap"] > 0.15
                else:
                    # Composite: count active warning signals across 4 orthogonal axes
                    warns = 0
                    if rec["kl"] > 0.095:
                        warns += 1
                    if rec["ent"] < 0.48:
                        warns += 1
                    if rec["gap"] > 0.095:
                        warns += 1
                    if rec["trunc"] > 10.5:
                        warns += 1
                    if warns >= 2:
                        yellow_streak += 1
                    else:
                        yellow_streak = 0
                    fired = yellow_streak >= 3

                if fired:
                    if s < onset_step:
                        false_alarms += 1
                    else:
                        detect_step = s
                        break

        wasted = max(0, detect_step - onset_step)
        lead_time = irreversible_step - detect_step
        saved_steps = max(0, manual_waste - wasted)
        saved_gpu_hrs = saved_steps * (step_minutes / 60.0) * gpus
        saved_usd = saved_gpu_hrs * gpu.hourly_usd

        rows.append(
            GuardEvaluationRow(
                policy=label,
                detect_step=detect_step,
                onset_step=onset_step,
                lead_time_steps=lead_time,
                false_alarms=false_alarms,
                wasted_steps=wasted,
                saved_gpu_hours_128h100=round(saved_gpu_hrs, 1),
                saved_usd=round(saved_usd, 1),
            )
        )
    return rows


def _print_modes(rows: list[CollapseModeSummary]) -> None:
    print("\n=== Scenario 1: Healthy Baseline vs 4 Collapse Modes (Step 200) ===")
    print(
        f"{'Mode':<22} {'Proxy':>6} {'Eval':>6} {'Gap':>6} {'Len':>6} "
        f"{'KL':>7} {'Ent':>6} {'Clip':>6} {'BreakStep':>10}"
    )
    for r in rows:
        brk = "None" if r.collapse_step < 0 else str(r.collapse_step)
        print(
            f"{r.mode:<22} {r.proxy_reward_s200:>6.3f} {r.true_eval_s200:>6.3f} "
            f"{r.proxy_true_gap:>6.3f} {r.mean_len_s200:>6d} {r.kl_s200:>7.4f} "
            f"{r.entropy_s200:>6.3f} {r.clip_frac_s200:>6.3f} {brk:>10}"
        )


def _print_kl(rows: list[KlControllerRow]) -> None:
    print("\n=== Scenario 2: KL Controllers & Unbiased Low-Variance k3 vs Unbiased k1 ===")
    print(
        f"{'Controller':<30} {'Est':<15} {'MeanKL':>7} {'MaxKL':>7} "
        f"{'MC_RMSE':>8} {'NegTok%':>8} {'Eval':>6} {'Gap':>6}"
    )
    for r in rows:
        print(
            f"{r.controller:<30} {r.estimator:<15} {r.mean_kl:>7.4f} {r.max_kl:>7.4f} "
            f"{r.mc_rmse:>8.5f} {r.neg_token_pct:>7.1f}% {r.final_true_eval:>6.3f} {r.proxy_gap:>6.3f}"
        )


def _print_entropy(rows: list[EntropyClipRow]) -> None:
    print("\n=== Scenario 3: Clip-Higher & Soft Overlong Length Shaping ===")
    print(
        f"{'Strategy':<36} {'Eps':<10} {'HalfLife':>9} {'Ent@300':>8} "
        f"{'Trunc%':>7} {'Pass@1':>7} {'Pass@8':>7}"
    )
    for r in rows:
        eps = f"{r.eps_low:.2f}/{r.eps_high:.2f}"
        print(
            f"{r.strategy:<36} {eps:<10} {r.entropy_half_life_steps:>9d} "
            f"{r.entropy_at_s300:>8.2f} {r.trunc_ratio_pct:>6.1f}% "
            f"{r.pass1_pct:>6.1f}% {r.pass8_pct:>6.1f}%"
        )


def _print_guard(rows: list[GuardEvaluationRow]) -> None:
    print("\n=== Scenario 4: Circuit-Breaker Auto-Rollback Guard (Onset=240, Irreversible=285, 128xH100) ===")
    print(
        f"{'Guard Policy':<34} {'Detect':>7} {'Lead':>6} {'FalseAlm':>9} "
        f"{'WasteStp':>9} {'SavedGPUh':>10} {'SavedUSD':>9}"
    )
    for r in rows:
        print(
            f"{r.policy:<34} {r.detect_step:>7d} {r.lead_time_steps:>+6d} {r.false_alarms:>9d} "
            f"{r.wasted_steps:>9d} {r.saved_gpu_hours_128h100:>10.1f} {r.saved_usd:>9.1f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reward hacking & policy collapse guard simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "modes", "kl", "entropy", "guard"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "modes"):
        _print_modes(simulate_collapse_modes())
    if args.scenario in ("all", "kl"):
        _print_kl(simulate_kl_controllers())
    if args.scenario in ("all", "entropy"):
        _print_entropy(simulate_entropy_and_length())
    if args.scenario in ("all", "guard"):
        _print_guard(evaluate_guard_state_machine())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
