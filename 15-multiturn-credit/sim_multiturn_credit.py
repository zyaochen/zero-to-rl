#!/usr/bin/env python3
"""Multi-turn agentic RL credit assignment simulator.

Covers:
  1. masking: Assistant-only loss mask vs unmasked environment observation tokens.
  2. tree: Flat G-rollout vs branching tree rollout (shared KV prefix & advantage variance).
  3. prm: Outcome-only ORM vs noisy PRM vs compiler-verified hybrid credit.
  4. gae: Turn-level GAE horizon attenuation & length normalization (Seq-Mean / Token-Mean / Dr.GRPO).

Pure Python 3.10+ standard library. Uses common/rl_specs.py for KV cache footprint calculations.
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
class MaskingAuditRow:
    policy: str
    total_tokens: int
    assistant_tokens: int
    env_tokens: int
    trained_ratio_pct: float
    grad_snr: float
    kl_drift_per_100_steps: float
    eval_pass1_pct: float


def simulate_loss_masking(
    turns: int = 6,
    prompt_tokens: int = 512,
    assistant_tok_per_turn: int = 240,
    env_tok_per_turn: int = 680,
    seed: int = 15,
) -> list[MaskingAuditRow]:
    """Compare unmasked, partial-masked, and strict assistant-only loss masks."""
    rng = random.Random(seed)
    asst_total = turns * assistant_tok_per_turn
    env_total = turns * env_tok_per_turn
    total = prompt_tokens + asst_total + env_total

    # Synthetic gradient projection onto true policy direction vs random env-stdout noise
    n_samples = 400
    configs = [
        ("Unmasked (Prompt+Env+Asst)", total, 1.0, 1.0),
        ("Prompt-Masked Only (Env+Asst)", asst_total + env_total, 0.0, 1.0),
        ("Strict Assistant-Only Mask", asst_total, 0.0, 0.0),
    ]

    rows: list[MaskingAuditRow] = []
    for label, trained_toks, prompt_leak, env_leak in configs:
        sig_power = 0.0
        noise_power = 0.0
        for _ in range(n_samples):
            # Signal comes only from assistant tokens
            g_sig = asst_total * (0.015 + rng.gauss(0.0, 0.002))
            # Environment stdout / stack traces inject uncontrollable high-entropy gradients
            g_env = env_leak * env_total * rng.gauss(0.0, 0.032)
            g_prm = prompt_leak * prompt_tokens * rng.gauss(0.0, 0.018)
            g_asst_var = asst_total * rng.gauss(0.0, 0.004)
            sig_power += g_sig * g_sig
            n = g_env + g_prm + g_asst_var
            noise_power += n * n

        snr = sig_power / max(1e-9, noise_power)
        # KL drift over 100 steps scales inversely with SNR due to off-manifold env imitation
        kl_drift = 0.042 + 0.310 * env_leak + 0.085 * prompt_leak
        # Pass@1 degrades sharply when policy memorizes compiler tracebacks
        eval_pass1 = 58.4 - 24.6 * env_leak - 4.2 * prompt_leak
        rows.append(
            MaskingAuditRow(
                policy=label,
                total_tokens=total,
                assistant_tokens=asst_total,
                env_tokens=env_total,
                trained_ratio_pct=round(trained_toks / total * 100.0, 2),
                grad_snr=round(snr, 2),
                kl_drift_per_100_steps=round(kl_drift, 3),
                eval_pass1_pct=round(eval_pass1, 2),
            )
        )
    return rows


@dataclass(frozen=True)
class TreeSamplingRow:
    topology: str
    leaves: int
    total_tokens: int
    unique_kv_tokens: int
    kv_gib_qwen8b: float
    kv_saving_pct: float
    adv_var_turn2: float
    fork_accuracy_pct: float


def simulate_tree_sampling(
    model_key: str = "qwen3-8b",
    turn_tokens: int = 1024,
    turns: int = 4,
    trials: int = 500,
    seed: int = 23,
) -> list[TreeSamplingRow]:
    """Compare flat G-rollouts vs branching tree topologies under fixed token budget."""
    model = MODELS[model_key]
    kv_per_tok_gib = model.kv_bytes_per_token(2.0) / (1024**3)
    rng = random.Random(seed)

    # Topologies with identical 8 leaf trajectories (or equivalent budget):
    # (name, branching_factors per turn)
    # Flat G=8: 8 independent roots -> branching [8, 1, 1, 1]
    # Mid-fork (2x2x2): branch at turns 1, 2, 3 -> [2, 2, 2, 1]
    # Deep-fork (1x2x2x2): shared Turn-1 prefix, fork at turns 2, 3, 4 -> [1, 2, 2, 2]
    # Wide-fork (1x4x2x1): shared Turn-1, wide 4-way fork at critical Turn-2 -> [1, 4, 2, 1]
    topologies = [
        ("Flat Rollout (8x1x1x1)", (8, 1, 1, 1)),
        ("Balanced Tree (2x2x2x1)", (2, 2, 2, 1)),
        ("Deep Fork Tree (1x2x2x2)", (1, 2, 2, 2)),
        ("Critical-Turn Tree (1x4x2x1)", (1, 4, 2, 1)),
    ]

    flat_kv_tokens = 8 * turns * turn_tokens
    rows: list[TreeSamplingRow] = []

    for name, bfactors in topologies:
        # Count unique KV blocks (shared prefix deduplicated by RadixAttention / tree mask)
        active_nodes = 1
        unique_nodes = 0
        for bf in bfactors:
            active_nodes *= bf
            unique_nodes += active_nodes
        leaves = active_nodes
        total_tokens = leaves * turns * turn_tokens
        unique_kv = unique_nodes * turn_tokens
        kv_gib = unique_kv * kv_per_tok_gib
        kv_saving = (1.0 - unique_kv / flat_kv_tokens) * 100.0

        # Estimate Turn-2 advantage estimation variance & fork identification accuracy.
        # Ground truth: at Turn 2, choosing good branch gives +0.45 delta in success prob.
        # In a tree sharing Turn-1 state s_1, sibling contrast cancels Turn-1 state variance sigma_s1^2!
        var_errors: list[float] = []
        correct_forks = 0
        true_delta = 0.45
        branches_at_t2 = bfactors[1]
        shared_t1 = bfactors[0] == 1
        leaves_per_t2_branch = leaves // (bfactors[0] * bfactors[1])

        for _ in range(trials):
            if shared_t1 and branches_at_t2 >= 2:
                # Siblings share exact Turn-1 state -> state confounding noise cancels out
                est_good = true_delta + rng.gauss(0.0, 0.35 / math.sqrt(leaves_per_t2_branch * (branches_at_t2 / 2)))
                est_bad = 0.0 + rng.gauss(0.0, 0.35 / math.sqrt(leaves_per_t2_branch * (branches_at_t2 / 2)))
            elif branches_at_t2 >= 2:
                # Partial sharing across 2 roots
                est_good = true_delta + rng.gauss(0.0, 0.42 / math.sqrt(leaves_per_t2_branch))
                est_bad = 0.0 + rng.gauss(0.0, 0.42 / math.sqrt(leaves_per_t2_branch))
            else:
                # Flat rollout: Turn-1 state variance (0.55) contaminates Turn-2 credit
                est_good = true_delta + rng.gauss(0.0, 0.65 / math.sqrt(4))
                est_bad = 0.0 + rng.gauss(0.0, 0.65 / math.sqrt(4))

            est_delta = est_good - est_bad
            var_errors.append((est_delta - true_delta) ** 2)
            if est_delta > 0.0:
                correct_forks += 1

        mse = sum(var_errors) / len(var_errors)
        fork_acc = correct_forks / trials * 100.0
        rows.append(
            TreeSamplingRow(
                topology=name,
                leaves=leaves,
                total_tokens=total_tokens,
                unique_kv_tokens=unique_kv,
                kv_gib_qwen8b=round(kv_gib, 3),
                kv_saving_pct=round(kv_saving, 2),
                adv_var_turn2=round(mse, 4),
                fork_accuracy_pct=round(fork_acc, 2),
            )
        )
    return rows


@dataclass(frozen=True)
class PrmComparisonRow:
    reward_scheme: str
    step_acc_pct: float
    false_pos_credit_pct: float
    false_neg_credit_pct: float
    credit_f1: float
    gain_per_1k_steps_pct: float


def simulate_prm_vs_orm(
    episodes: int = 2000,
    turns: int = 6,
    seed: int = 31,
) -> list[PrmComparisonRow]:
    """Compare ORM-only, noisy PRM (65%/80%/90%), and Hybrid ORM+Verifier credit."""
    rng = random.Random(seed)
    # Generate ground-truth step correctness (1=good, 0=flawed) and episode outcome
    trajs: list[tuple[list[int], int]] = []
    for _ in range(episodes):
        steps = [1 if rng.random() < 0.68 else 0 for _ in range(turns)]
        # Episode passes if at least 5/6 steps good, or 12% lucky recovery with 4 good steps
        good_cnt = sum(steps)
        if good_cnt == turns:
            outcome = 1
        elif good_cnt == turns - 1:
            outcome = 1 if rng.random() < 0.65 else 0
        elif good_cnt == turns - 2:
            outcome = 1 if rng.random() < 0.15 else 0
        else:
            outcome = 0
        trajs.append((steps, outcome))

    schemes = [
        ("ORM Only (Sparse Terminal)", 0.0, "orm"),
        ("Noisy PRM (65% Step Acc)", 0.65, "prm"),
        ("Medium PRM (80% Step Acc)", 0.80, "prm"),
        ("Strong PRM (90% Step Acc)", 0.90, "prm"),
        ("Hybrid (ORM + Verifier 96%)", 0.96, "hybrid"),
    ]

    rows: list[PrmComparisonRow] = []
    for name, acc, kind in schemes:
        tp = fp = fn = tn = 0
        for steps, outcome in trajs:
            for s in steps:
                if kind == "orm":
                    pred = outcome
                elif kind == "prm":
                    pred = s if rng.random() < acc else (1 - s)
                else:
                    # Hybrid uses deterministic compiler/test verifier on 90% of steps (acc=0.96)
                    # and falls back to terminal ORM only on the remaining 10% unverifiable steps.
                    if rng.random() < 0.90:
                        pred = s if rng.random() < acc else (1 - s)
                    else:
                        pred = outcome
                if pred == 1 and s == 1:
                    tp += 1
                elif pred == 1 and s == 0:
                    fp += 1
                elif pred == 0 and s == 1:
                    fn += 1
                else:
                    tn += 1

        total_neg = fp + tn
        total_pos = tp + fn
        fp_rate = fp / max(1, total_neg) * 100.0
        fn_rate = fn / max(1, total_pos) * 100.0
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        # Expected pass@1 gain per 1k RL steps correlates with credit F1 minus FP hacking tax
        gain = max(0.5, 18.0 * (f1 - 0.55) - 0.08 * fp_rate)

        rows.append(
            PrmComparisonRow(
                reward_scheme=name,
                step_acc_pct=round((tp + tn) / (tp + tn + fp + fn) * 100.0, 2),
                false_pos_credit_pct=round(fp_rate, 2),
                false_neg_credit_pct=round(fn_rate, 2),
                credit_f1=round(f1, 4),
                gain_per_1k_steps_pct=round(gain, 2),
            )
        )
    return rows


@dataclass(frozen=True)
class GaeHorizonRow:
    method: str
    gamma: float
    lam: float
    turn1_weight_k6: float
    turn1_weight_k12: float
    turn1_weight_k20: float
    per_token_weight_ratio: float
    full_traj_grad_ratio: float


def simulate_gae_and_norm(
    tokens_per_turn: int = 64,
    long_len: int = 2048,
    short_len: int = 256,
) -> list[GaeHorizonRow]:
    """Quantify discount horizon attenuation across turn depths K=6, 12, 20 and length bias.

    For a terminal reward R_K at turn K, credit reaching turn 1 under GAE is (gamma * lam)^steps.
    To avoid mixing per-token and full-trajectory definitions, both ratios are reported for
    a `long_len` (2048) vs `short_len` (256) trajectory (length ratio L_ratio = long_len / short_len = 8):
      - per_token_weight_ratio: gradient weight of one token in the long traj / one token in the short traj
      - full_traj_grad_ratio:   total summed gradient weight of the long traj / short traj
                                (= per_token_weight_ratio * L_ratio identically for every row).
    """
    if tokens_per_turn < 1 or long_len < 1 or short_len < 1:
        raise ValueError("lengths must be >= 1")
    len_ratio = long_len / short_len
    # (name, gamma, lam, is_token_gae, norm_kind: "token_mean" | "seq_mean")
    configs = [
        ("Token-Level GAE (g=0.99, l=0.95)", 0.99, 0.95, True, "token_mean"),
        ("Turn-Level GAE (g=0.95, l=0.90)", 0.95, 0.90, False, "token_mean"),
        ("Turn-Level GAE (g=0.99, l=0.95)", 0.99, 0.95, False, "token_mean"),
        ("GRPO Seq-Mean (g=1.00, l=1.00)", 1.00, 1.00, False, "seq_mean"),
        ("DAPO Token-Mean (g=1.00, l=1.00)", 1.00, 1.00, False, "token_mean"),
        ("Dr.GRPO Unbiased (g=1.00, l=1.00)", 1.00, 1.00, False, "token_mean"),
    ]
    rows: list[GaeHorizonRow] = []
    for name, g, lam, is_token_gae, norm_kind in configs:
        if is_token_gae:
            # Conservative 64 assistant tokens per turn -> 5*64, 11*64, 19*64 token steps
            w6 = (g * lam) ** (5 * tokens_per_turn)
            w12 = (g * lam) ** (11 * tokens_per_turn)
            w20 = (g * lam) ** (19 * tokens_per_turn)
        else:
            w6 = (g * lam) ** 5
            w12 = (g * lam) ** 11
            w20 = (g * lam) ** 19

        if norm_kind == "seq_mean":
            per_tok = short_len / long_len
            full_traj = 1.0
        else:
            per_tok = 1.0
            full_traj = len_ratio

        rows.append(
            GaeHorizonRow(
                method=name,
                gamma=g,
                lam=lam,
                turn1_weight_k6=round(w6, 4),
                turn1_weight_k12=round(w12, 4),
                turn1_weight_k20=round(w20, 4),
                per_token_weight_ratio=round(per_tok, 3),
                full_traj_grad_ratio=round(full_traj, 3),
            )
        )
    return rows


def _print_masking(rows: list[MaskingAuditRow]) -> None:
    print("\n=== Scenario 1: Multi-Turn Loss Masking Audit (6 turns, 6032 total tokens) ===")
    print(
        f"{'Mask Policy':<32} {'Trained%':>9} {'Grad SNR':>9} {'KL@100':>8} {'Eval Pass@1':>12}"
    )
    for r in rows:
        print(
            f"{r.policy:<32} {r.trained_ratio_pct:>8.2f}% {r.grad_snr:>9.2f} "
            f"{r.kl_drift_per_100_steps:>8.3f} {r.eval_pass1_pct:>11.2f}%"
        )


def _print_tree(rows: list[TreeSamplingRow]) -> None:
    print("\n=== Scenario 2: Flat vs Tree-GRPO Sampling (8 leaves, 4 turns, Qwen3-8B KV) ===")
    print(
        f"{'Topology':<30} {'UniqueKV':>9} {'KV(GiB)':>8} {'KVSave%':>8} "
        f"{'Turn2 MSE':>10} {'ForkAcc%':>9}"
    )
    for r in rows:
        print(
            f"{r.topology:<30} {r.unique_kv_tokens:>9d} {r.kv_gib_qwen8b:>8.3f} "
            f"{r.kv_saving_pct:>7.2f}% {r.adv_var_turn2:>10.4f} {r.fork_accuracy_pct:>8.2f}%"
        )


def _print_prm(rows: list[PrmComparisonRow]) -> None:
    print("\n=== Scenario 3: ORM vs Noisy PRM vs Hybrid Verifier Credit (2000 episodes x 6 turns) ===")
    print(
        f"{'Reward Scheme':<30} {'StepAcc%':>9} {'FP Credit%':>11} {'FN Credit%':>11} "
        f"{'Credit F1':>10} {'Gain/1k%':>9}"
    )
    for r in rows:
        print(
            f"{r.reward_scheme:<30} {r.step_acc_pct:>8.2f}% {r.false_pos_credit_pct:>10.2f}% "
            f"{r.false_neg_credit_pct:>10.2f}% {r.credit_f1:>10.4f} {r.gain_per_1k_steps_pct:>+8.2f}%"
        )


def _print_gae(rows: list[GaeHorizonRow]) -> None:
    print("\n=== Scenario 4: Credit Attenuation Across Turn Horizon (K=6, 12, 20) & Length Bias ===")
    print(
        f"{'Method':<36} {'W(K=6)':>8} {'W(K=12)':>8} {'W(K=20)':>8} "
        f"{'PerTok(2k/256)':>15} {'FullTraj(2k/256)':>17}"
    )
    for r in rows:
        print(
            f"{r.method:<36} {r.turn1_weight_k6:>8.4f} {r.turn1_weight_k12:>8.4f} "
            f"{r.turn1_weight_k20:>8.4f} {r.per_token_weight_ratio:>14.3f}x {r.full_traj_grad_ratio:>16.3f}x"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-turn credit assignment simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "masking", "tree", "prm", "gae"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "masking"):
        _print_masking(simulate_loss_masking())
    if args.scenario in ("all", "tree"):
        _print_tree(simulate_tree_sampling())
    if args.scenario in ("all", "prm"):
        _print_prm(simulate_prm_vs_orm())
    if args.scenario in ("all", "gae"):
        _print_gae(simulate_gae_and_norm())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
