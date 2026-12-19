#!/usr/bin/env python3
"""Preference alignment and DPO family simulator (DPO, IPO, SimPO, DPO+NLL).

Models gradient dynamics & likelihood displacement, length bias of summed vs
length-normalized log-probabilities, reference-model memory/compute strategies
across common/rl_specs.py baselines, and KL drift under noisy preference labels.

Examples:
    python3 sim_dpo.py --scenario all
    python3 sim_dpo.py --scenario dynamics
    python3 sim_dpo.py --scenario length_bias
    python3 sim_dpo.py --scenario ref_memory --model qwen3.8-27b --gpu h100-80g
    python3 sim_dpo.py --scenario variants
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

DEFAULT_TRAIN_MFU = 0.42
DEFAULT_PREFILL_MFU = 0.55
FRAMEWORK_OVERHEAD_GIB = 3.5


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def log_sigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x))."""
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


@dataclass(frozen=True)
class DynamicsPoint:
    """Loss and gradient push force w.r.t. log-ratio margin h."""

    margin_h: float
    dpo_loss: float
    dpo_push: float
    ipo_loss: float
    ipo_push: float
    simpo_loss: float
    simpo_push: float


@dataclass(frozen=True)
class DisplacementResult:
    """Final chosen/rejected log-prob trajectory under coupled gradient dynamics."""

    method: str
    steps: int
    init_logp_w: float
    final_logp_w: float
    delta_logp_w: float
    init_logp_l: float
    final_logp_l: float
    final_margin: float


@dataclass(frozen=True)
class LengthBiasRow:
    """Summed (DPO) vs length-normalized (SimPO) implicit reward bias across length ratios."""

    len_w: int
    len_l: int
    ratio_w_over_l: float
    dpo_raw_diff: float
    dpo_beta_margin: float
    dpo_wrong_sign: bool
    simpo_avg_diff: float
    simpo_margin: float


@dataclass(frozen=True)
class RefStrategyRow:
    """Per-GPU memory, step time, and cost across 4 reference-model strategies."""

    strategy: str
    model_name: str
    gpu_name: str
    policy_static_gib: float
    ref_static_gib: float
    dynamic_gib: float
    total_gib: float
    fits: bool
    ref_fwd_s: float
    train_s: float
    total_s: float
    usd_per_100k_pairs: float


@dataclass(frozen=True)
class VariantNoiseRow:
    """KL drift and clean-pair margin after training with noisy preference flips."""

    method: str
    noise_pct: float
    final_margin: float
    kl_proxy: float
    overfit_flag: bool


def eval_gradient_dynamics(
    margins: tuple[float, ...] = (-4.0, -2.0, 0.0, 2.0, 5.0, 8.0, 10.0),
    beta_dpo: float = 0.1,
    tau_ipo: float = 0.1,
    beta_simpo: float = 2.0,
    gamma_simpo: float = 1.0,
) -> list[DynamicsPoint]:
    """Compare loss and push force (-dL/dh) for DPO, IPO, and SimPO.

    Note: for SimPO, margin_h is mapped to per-token average logp diff u = h / 10.0
    so all three curves sit on a comparable x-axis scale.
    """
    target_ipo = 1.0 / (2.0 * tau_ipo)  # 5.0 when tau=0.1
    out: list[DynamicsPoint] = []
    for h in margins:
        dpo_loss = -log_sigmoid(beta_dpo * h)
        dpo_push = beta_dpo * sigmoid(-beta_dpo * h)

        ipo_loss = (h - target_ipo) ** 2
        ipo_push = 2.0 * (target_ipo - h)  # turns negative for h > target_ipo!

        u = h / 10.0
        simpo_arg = beta_simpo * u - gamma_simpo
        simpo_loss = -log_sigmoid(simpo_arg)
        simpo_push = (beta_simpo / 10.0) * sigmoid(-simpo_arg)

        out.append(
            DynamicsPoint(
                margin_h=h,
                dpo_loss=dpo_loss,
                dpo_push=dpo_push,
                ipo_loss=ipo_loss,
                ipo_push=ipo_push,
                simpo_loss=simpo_loss,
                simpo_push=simpo_push,
            )
        )
    return out


def simulate_likelihood_displacement(
    steps: int = 80,
    lr: float = 0.18,
    beta: float = 0.1,
    tau: float = 0.1,
    nll_weight: float = 0.25,
    coupling: float = 0.85,
) -> list[DisplacementResult]:
    """Simulate chosen & rejected log-prob trajectories under shared-feature coupling.

    When chosen and rejected share similar tokens/features, pushing down logp(y_l)
    bleeds into logp(y_w) with coupling rho (and asymmetric step scaling when rejected
    tokens sit in steeper softmax tails, modeled by alpha_l > alpha_w).
    """
    # Initial reference-anchored average log-probabilities (in nats).
    init_w, init_l = -1.20, -1.35
    # Asymmetric susceptibility: pushing down rejected response moves faster than
    # lifting chosen response near high-probability mode (Razin et al. 2024).
    alpha_w, alpha_l = 0.70, 1.35

    results: list[DisplacementResult] = []
    for method in ("DPO", "IPO", "SimPO", "DPO+NLL"):
        lw, ll = init_w, init_l
        for _ in range(steps):
            h = (lw - init_w) - (ll - init_l)
            if method == "DPO":
                push = beta * sigmoid(-beta * h)
                nll_push = 0.0
            elif method == "IPO":
                target = 1.0 / (2.0 * tau)
                # Scaled to keep step size comparable in average logp space.
                push = 0.05 * (target * 0.2 - h)
                nll_push = 0.0
            elif method == "SimPO":
                push = 0.25 * sigmoid(0.5 - 2.0 * (lw - ll))
                nll_push = 0.0
            else:  # DPO+NLL
                push = beta * sigmoid(-beta * h)
                # Real NLL gradient wrt logp vanishes smoothly as p = exp(lw) -> 1 (lw -> 0).
                nll_push = nll_weight * (1.0 - math.exp(min(0.0, lw)))

            # Coupled updates:
            # Increasing lw moves lw by +alpha_w*push and ll by +coupling*alpha_w*push.
            # Decreasing ll moves ll by -alpha_l*push and lw by -coupling*alpha_l*push.
            d_lw = lr * ((alpha_w - coupling * alpha_l) * push + alpha_w * nll_push)
            d_ll = lr * ((coupling * alpha_w - alpha_l) * push + coupling * alpha_w * nll_push)
            lw = min(-0.02, lw + d_lw)
            ll = min(-0.02, ll + d_ll)

        results.append(
            DisplacementResult(
                method=method,
                steps=steps,
                init_logp_w=init_w,
                final_logp_w=lw,
                delta_logp_w=lw - init_w,
                init_logp_l=init_l,
                final_logp_l=ll,
                final_margin=lw - ll,
            )
        )
    return results


def eval_length_bias(
    avg_logp_w: float = -1.10,
    avg_logp_l: float = -1.25,
    base_len_l: int = 256,
    ratios: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    beta_dpo: float = 0.1,
    beta_simpo: float = 2.0,
    gamma_simpo: float = 1.0,
) -> list[LengthBiasRow]:
    """Quantify length bias when chosen has better per-token quality (-1.10 > -1.25)
    but varies in response length relative to rejected.

    Because per-token log-probabilities are negative, summing over a much longer
    chosen response flips the raw sum diff negative even though per-token quality
    is higher, creating strong length bias if reference logp cancels imperfectly.
    """
    rows: list[LengthBiasRow] = []
    for ratio in ratios:
        len_w = round(base_len_l * ratio)
        sum_w = len_w * avg_logp_w
        sum_l = base_len_l * avg_logp_l
        raw_diff = sum_w - sum_l
        dpo_margin = beta_dpo * raw_diff
        avg_diff = avg_logp_w - avg_logp_l  # +0.15 independent of length
        simpo_margin = beta_simpo * avg_diff - gamma_simpo
        rows.append(
            LengthBiasRow(
                len_w=len_w,
                len_l=base_len_l,
                ratio_w_over_l=ratio,
                dpo_raw_diff=raw_diff,
                dpo_beta_margin=dpo_margin,
                dpo_wrong_sign=raw_diff < 0.0,
                simpo_avg_diff=avg_diff,
                simpo_margin=simpo_margin,
            )
        )
    return rows


def eval_ref_memory_strategies(
    model: ModelSpec,
    gpu: GpuSpec,
    world_size: int = 8,
    prompts_per_step: int = 64,
    micro_batch: int = 2,
    prompt_len: int = 512,
    response_len: int = 512,
) -> list[RefStrategyRow]:
    """Compare 4 reference-model strategies on per-GPU memory, step time, and 100k-pair cost."""
    seq_len = prompt_len + response_len
    eff_mb = micro_batch * 2  # concatenated chosen + rejected forward
    total_tokens_per_step = prompts_per_step * 2 * seq_len

    # Chunked cross-entropy + gradient checkpointing activation footprint.
    bth = eff_mb * seq_len * model.hidden_size
    act_gib = (2.0 * bth * model.layers + 34.0 * bth) / GIB
    logits_gib = (eff_mb * max(256, seq_len // 8) * model.vocab_size * 8.0) / GIB
    dynamic_gib = act_gib + logits_gib + FRAMEWORK_OVERHEAD_GIB

    eff_train_flops_s = gpu.bf16_tflops * 1e12 * DEFAULT_TRAIN_MFU * world_size
    eff_fwd_flops_s = gpu.bf16_tflops * 1e12 * DEFAULT_PREFILL_MFU * world_size

    base_train_s = (
        total_tokens_per_step * model.training_flops_per_token(checkpointing=True)
    ) / eff_train_flops_s
    # LoRA skips base dW GEMM -> 6*N instead of 8*N with checkpointing.
    lora_train_s = base_train_s * 0.75
    ref_fwd_s = (
        total_tokens_per_step * model.prefill_flops_per_token()
    ) / eff_fwd_flops_s

    zero3_b = adamw_state_bytes_per_param(3, world_size)
    full_policy_static_gib = model.params_b * 1e9 * zero3_b / GIB
    unsharded_ref_gib = model.weight_gib(2.0)
    sharded_ref_gib = unsharded_ref_gib / world_size
    # LoRA (r=32 all-linear ~0.6% params) static on ZeRO-3: base sharded BF16 + tiny LoRA states.
    lora_static_gib = sharded_ref_gib + (model.params_b * 0.006 * 1e9 * zero3_b / GIB)

    configs = [
        ("Online Ref (Unsharded)", full_policy_static_gib, unsharded_ref_gib, ref_fwd_s, base_train_s),
        ("Online Ref (ZeRO-3)", full_policy_static_gib, sharded_ref_gib, ref_fwd_s, base_train_s),
        ("LoRA disable_adapter", lora_static_gib, 0.0, ref_fwd_s, lora_train_s),
        ("Precompute / SimPO", full_policy_static_gib, 0.0, 0.0, base_train_s),
    ]

    steps_for_100k = 100_000.0 / prompts_per_step
    rows: list[RefStrategyRow] = []
    for name, pol_gib, ref_gib, rf_s, tr_s in configs:
        tot_gib = pol_gib + ref_gib + dynamic_gib
        tot_s = rf_s + tr_s
        cost_100k = (tot_s * steps_for_100k / 3600.0) * world_size * gpu.hourly_usd
        rows.append(
            RefStrategyRow(
                strategy=name,
                model_name=model.name,
                gpu_name=gpu.name,
                policy_static_gib=pol_gib,
                ref_static_gib=ref_gib,
                dynamic_gib=dynamic_gib,
                total_gib=tot_gib,
                fits=tot_gib <= gpu.hbm_gib,
                ref_fwd_s=rf_s,
                train_s=tr_s,
                total_s=tot_s,
                usd_per_100k_pairs=cost_100k,
            )
        )
    return rows


def eval_noisy_label_robustness(
    noise_rates: tuple[float, ...] = (0.0, 0.10, 0.20),
    steps: int = 160,
    lr: float = 0.25,
) -> list[VariantNoiseRow]:
    """Simulate expected-gradient convergence of DPO, IPO, and SimPO under label noise p.

    With flip probability p, the expected preference loss is (1-p)*L(h) + p*L(-h).
    At p=0 (deterministic labels), DPO pushes h -> +inf (unbounded KL drift), while
    IPO converges to finite fixed point h* = (1 - 2p) / (2 * tau).
    """
    beta_dpo = 0.1
    tau_ipo = 0.1
    target_ipo = 1.0 / (2.0 * tau_ipo)
    beta_simpo = 2.0
    gamma_simpo = 1.0

    rows: list[VariantNoiseRow] = []
    for p in noise_rates:
        for method in ("DPO", "IPO", "SimPO"):
            h = 0.0
            for _ in range(steps):
                if method == "DPO":
                    # Expected push: (1-p)*beta*sig(-beta*h) - p*beta*sig(beta*h)
                    push = (1.0 - p) * beta_dpo * sigmoid(-beta_dpo * h) - p * beta_dpo * sigmoid(
                        beta_dpo * h
                    )
                    h += lr * 10.0 * push
                elif method == "IPO":
                    # Expected push: (1-p)*2*(T - h) - p*2*(T + h) = 2*((1-2p)*T - h)
                    push = 2.0 * ((1.0 - 2.0 * p) * target_ipo - h)
                    h += lr * 0.15 * push
                else:  # SimPO in scaled log-ratio space u = h / 10
                    u = h / 10.0
                    push = (1.0 - p) * beta_simpo * sigmoid(gamma_simpo - beta_simpo * u) - (
                        p * beta_simpo * sigmoid(gamma_simpo + beta_simpo * u)
                    )
                    h += lr * 0.8 * push

            # Quadratic KL proxy proportional to (h / 5)^2.
            kl_proxy = (h / 5.0) ** 2
            rows.append(
                VariantNoiseRow(
                    method=method,
                    noise_pct=p * 100.0,
                    final_margin=h,
                    kl_proxy=kl_proxy,
                    overfit_flag=(h > 12.0),
                )
            )
    return rows


def run_dynamics_scenario() -> None:
    print("=== Scenario 1A: Gradient Push Force (-dL/dh) Across Implicit Margin h ===")
    hdr = (
        f"{'Margin h':>8} {'DPO_L':>8} {'DPO_push':>9} "
        f"{'IPO_L':>8} {'IPO_push':>9} {'SimPO_L':>8} {'SimPO_push':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for pt in eval_gradient_dynamics():
        print(
            f"{pt.margin_h:>8.1f} {pt.dpo_loss:>8.4f} {pt.dpo_push:>9.4f} "
            f"{pt.ipo_loss:>8.4f} {pt.ipo_push:>+9.4f} "
            f"{pt.simpo_loss:>8.4f} {pt.simpo_push:>11.4f}"
        )

    print("\n=== Scenario 1B: Likelihood Displacement Trajectory (80 steps, coupling=0.85) ===")
    hdr2 = (
        f"{'Method':<10} {'Init_w':>8} {'Final_w':>8} {'Delta_w':>9} "
        f"{'Init_l':>8} {'Final_l':>8} {'Margin':>8}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for res in simulate_likelihood_displacement():
        print(
            f"{res.method:<10} {res.init_logp_w:>8.3f} {res.final_logp_w:>8.3f} "
            f"{res.delta_logp_w:>+9.3f} {res.init_logp_l:>8.3f} "
            f"{res.final_logp_l:>8.3f} {res.final_margin:>+8.3f}"
        )
    print()


def run_length_bias_scenario() -> None:
    print(
        "=== Scenario 2: Length Bias (avg_logp_w=-1.10 > avg_logp_l=-1.25, "
        "L_l=256, beta_dpo=0.1) ==="
    )
    hdr = (
        f"{'L_w':>5} {'L_l':>5} {'Ratio':>6} {'DPO_SumDiff':>12} "
        f"{'DPO_bMargin':>12} {'SignFlip':>9} {'SimPO_Avg':>10} {'SimPO_M':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in eval_length_bias():
        flip = "FLIP!" if r.dpo_wrong_sign else "ok"
        print(
            f"{r.len_w:>5d} {r.len_l:>5d} {r.ratio_w_over_l:>5.1f}x "
            f"{r.dpo_raw_diff:>+12.2f} {r.dpo_beta_margin:>+12.2f} {flip:>9} "
            f"{r.simpo_avg_diff:>+10.3f} {r.simpo_margin:>+9.3f}"
        )
    print()


def run_ref_memory_scenario(model_key: str, gpu_key: str, world_size: int) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 3: Reference Model Engineering Strategies "
        f"({model.name} on {world_size}x {gpu.name}, ZeRO-3, L=1024) ==="
    )
    hdr = (
        f"{'Strategy':<24} {'Pol(G)':>7} {'Ref(G)':>7} {'Dyn(G)':>7} "
        f"{'Tot(G)':>7} {'Fit':>4} {'Ref(s)':>7} {'Trn(s)':>7} {'Tot(s)':>7} {'$/100k':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in eval_ref_memory_strategies(model, gpu, world_size=world_size):
        fit = "OK" if r.fits else "OOM"
        print(
            f"{r.strategy:<24} {r.policy_static_gib:>7.2f} {r.ref_static_gib:>7.2f} "
            f"{r.dynamic_gib:>7.2f} {r.total_gib:>7.2f} {fit:>4} "
            f"{r.ref_fwd_s:>7.2f} {r.train_s:>7.2f} {r.total_s:>7.2f} "
            f"${r.usd_per_100k_pairs:>7.2f}"
        )
    print()


def run_variants_scenario() -> None:
    print("=== Scenario 4: Robustness Under Preference Label Noise (160 steps) ===")
    hdr = f"{'Noise%':>7} {'Method':<8} {'FinalMargin':>12} {'KL_Proxy':>10} {'Overfit':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in eval_noisy_label_robustness():
        flag = "DRIFT!" if r.overfit_flag else "stable"
        print(
            f"{r.noise_pct:>6.0f}% {r.method:<8} {r.final_margin:>12.2f} "
            f"{r.kl_proxy:>10.2f} {flag:>8}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preference alignment and DPO simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "dynamics", "length_bias", "ref_memory", "variants"),
        default="all",
    )
    parser.add_argument("--model", choices=tuple(MODELS.keys()), default="qwen3.8-27b")
    parser.add_argument("--gpu", choices=tuple(GPUS.keys()), default="h100-80g")
    parser.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args()

    if args.scenario in ("all", "dynamics"):
        run_dynamics_scenario()
    if args.scenario in ("all", "length_bias"):
        run_length_bias_scenario()
    if args.scenario in ("all", "ref_memory"):
        run_ref_memory_scenario(args.model, args.gpu, args.gpus)
        run_ref_memory_scenario("llama3-70b", "h200-141g", args.gpus)
    if args.scenario in ("all", "variants"):
        run_variants_scenario()


if __name__ == "__main__":
    main()
