#!/usr/bin/env python3
"""Asynchronous off-policy RL simulator for RL-12.

Models:
  1. Decoupled producer-consumer GPU pool split (Rollout vs Trainer) vs sync barrier
  2. Policy staleness (tau) and Importance Sampling (IS) variance / Kish ESS collapse
  3. Off-policy IS estimators: Naive IS, PPO Clip, Asymmetric Clip (DAPO), Truncated IS (V-trace/TIS)
  4. Closed-loop staleness admission cap (tau_max) finding the Effective Goodput peak

Pure Python 3.10+ standard library; imports shared baselines from common/rl_specs.py.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.rl_specs import GPUS, MODELS, GpuSpec, ModelSpec

TRAIN_MFU = 0.42
DECODE_HBM_EFF = 0.72
SYNC_OVERHEAD_S = 1.8  # Pipelined NCCL weight broadcast across disaggregated pools

# Effective token-correlation length constants (in tokens) mapping per-token KL drift
# k_tok = kl_per_token_per_step * tau to effective local KL (K_eff = k_tok * L_eff):
#   - TOKEN_CORR_LEN = 8: local autoregressive correlation neighborhood around one token
#   - SEQ_BLOCK_DIVISOR = 16: within-sequence correlation block size (L_eff = seq_len / 16)
#   - SEGMENT_CORR_LEN = 32: multi-token reasoning-step segment used in IS estimator stress-test
#   - BOUNDED_CHUNK_CORR_LEN = 28: effective chunk correlation length under bounded-staleness micro-batching
TOKEN_CORR_LEN = 8.0
SEQ_BLOCK_DIVISOR = 16.0
SEGMENT_CORR_LEN = 32.0
BOUNDED_CHUNK_CORR_LEN = 28.0


@dataclass(frozen=True)
class PoolThroughputResult:
    """Steady-state throughput and GPU utilization for a given rollout/train split."""

    mode: str
    rollout_gpus: int
    train_gpus: int
    gen_rate_seq_s: float
    train_rate_seq_s: float
    system_seq_s: float
    rollout_util_pct: float
    train_util_pct: float
    cluster_util_pct: float
    speedup_vs_sync: float


@dataclass(frozen=True)
class StalenessStats:
    """Statistical health metrics under policy lag tau."""

    tau: int
    granularity: str
    mean_kl_seq: float
    ess_ratio: float
    clip_frac_pct: float
    ratio_p99: float
    ratio_std: float


@dataclass(frozen=True)
class EstimatorMetrics:
    """Comparison metrics for an off-policy IS estimator."""

    name: str
    tau: int
    ess_ratio: float
    weight_variance: float
    clip_or_trunc_pct: float
    bias_proxy_pct: float
    eff_grad_snr: float


def per_gpu_rates(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    prompt_len: int = 1024,
    mean_resp_len: int = 4096,
    sync_tail_penalty: float = 2.6,
    ppo_epochs: int = 1,
) -> tuple[float, float, float]:
    """Compute per-GPU sequence processing rates (seq/s/GPU) for long-CoT RLVR.

    In 16k-32k max-length RLVR on 80 GiB H100 (TP=4 for 27B), KV cache headroom
    caps steady rollout concurrency around batch=24 per replica (~320-400 tok/s/GPU
    after verifier/prefix overhead), whereas dense sequence-packed Actor training
    runs at 42% MFU (~0.30 seq/s/GPU). Thus Rollout consumes ~70-75% of GPU hours.

    Returns:
      (async_gen_seq_s_per_gpu, sync_gen_seq_s_per_gpu, train_seq_s_per_gpu)
    """
    seq_len = prompt_len + mean_resp_len
    tp = 4
    # KV-capacity constrained steady concurrency per TP=4 replica for long-CoT RLVR.
    batch = 24
    w_bytes = model.active_params_b * 1e9 * 2.0 / tp
    kv_bytes = batch * (prompt_len + mean_resp_len * 0.65) * model.kv_bytes_per_token(2.0) / tp
    dt_decode = (w_bytes + kv_bytes) / (gpu.hbm_bw_tb_s * 1e12 * DECODE_HBM_EFF)
    # Include small TP AllReduce + sampling/verifier host overhead (~25%).
    tok_s_per_gpu = (batch / (dt_decode * 1.25)) / tp
    async_gen_seq_s_per_gpu = (tok_s_per_gpu * 0.92) / mean_resp_len
    # Synchronous barrier suffers heavy-tail drain penalty (~2.6x slowdown).
    sync_gen_seq_s_per_gpu = async_gen_seq_s_per_gpu / sync_tail_penalty

    # Actor training rate: forward + backward (8*N_active with checkpointing) + ref logp (2*N_active)
    train_flops_per_seq = seq_len * (
        model.training_flops_per_token(checkpointing=True) * ppo_epochs
        + model.prefill_flops_per_token()
    )
    gpu_flops_s = gpu.bf16_tflops * 1e12 * TRAIN_MFU
    train_seq_s_per_gpu = gpu_flops_s / train_flops_per_seq

    return async_gen_seq_s_per_gpu, sync_gen_seq_s_per_gpu, train_seq_s_per_gpu


def simulate_pool_split(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    total_gpus: int = 64,
    rollout_gpus: int = 48,
    batch_seqs: int = 512,
    sync_tail_penalty: float = 2.4,
) -> PoolThroughputResult:
    """Compare a disaggregated async GPU split against an alternating sync cluster."""
    if rollout_gpus <= 0 or rollout_gpus >= total_gpus:
        raise ValueError("rollout_gpus must be strictly between 0 and total_gpus")
    train_gpus = total_gpus - rollout_gpus
    async_g, sync_g, train_r = per_gpu_rates(
        model, gpu, sync_tail_penalty=sync_tail_penalty
    )

    # Synchronous alternating baseline on all total_gpus:
    # Step time = T_rollout + T_train + T_weight_sync
    t_sync_rollout = batch_seqs / (total_gpus * sync_g)
    t_sync_train = batch_seqs / (total_gpus * train_r)
    sync_seq_s = batch_seqs / (t_sync_rollout + t_sync_train + SYNC_OVERHEAD_S)

    # Async decoupled steady-state:
    # Rollout pool generates continuously; periodic async weight broadcast costs ~3% duty cycle.
    gen_rate = rollout_gpus * async_g * 0.97
    train_rate = train_gpus * train_r * 0.98
    sys_rate = min(gen_rate, train_rate)

    rollout_util = 100.0 * (sys_rate / gen_rate) * 0.97
    train_util = 100.0 * (sys_rate / train_rate) * 0.98
    cluster_util = (rollout_gpus * rollout_util + train_gpus * train_util) / total_gpus

    return PoolThroughputResult(
        mode=f"async_{rollout_gpus}r_{train_gpus}t",
        rollout_gpus=rollout_gpus,
        train_gpus=train_gpus,
        gen_rate_seq_s=gen_rate,
        train_rate_seq_s=train_rate,
        system_seq_s=sys_rate,
        rollout_util_pct=rollout_util,
        train_util_pct=train_util,
        cluster_util_pct=cluster_util,
        speedup_vs_sync=sys_rate / sync_seq_s,
    )


def _sample_log_ratios(
    tau: int,
    *,
    num_samples: int = 4000,
    seq_len: int = 2048,
    kl_per_token_per_step: float = 1.5e-3,
    granularity: str = "token",
    seed: int = 42,
) -> list[float]:
    """Sample log importance ratios log(pi_new / pi_old) under staleness tau.

    Under local Gaussian policy drift with per-token KL = k_step * tau (~1.5e-3 nats/tok/step):
      For a single token window (~8 correlated tokens): k_eff = 8 * k_tok.
      For a full sequence of length L (effective L/16 independent blocks):
        log R_seq ~ N(-K_seq, 2*K_seq) where K_seq = k_tok * (L / 16).
    """
    if tau < 0:
        raise ValueError("tau must be >= 0")
    if tau == 0:
        return [0.0] * num_samples
    rng = random.Random(seed + tau * 31)
    k_tok = kl_per_token_per_step * tau
    if granularity == "token":
        k_eff = k_tok * TOKEN_CORR_LEN
    elif granularity == "sequence":
        k_eff = k_tok * max(1.0, seq_len / SEQ_BLOCK_DIVISOR)
    else:
        raise ValueError(f"unsupported granularity: {granularity}")

    mu = -k_eff
    sigma = math.sqrt(2.0 * k_eff)
    return [rng.gauss(mu, sigma) for _ in range(num_samples)]


def evaluate_staleness(
    tau: int,
    *,
    granularity: str = "token",
    seq_len: int = 2048,
    kl_per_token_per_step: float = 1.5e-3,
    eps_clip: float = 0.2,
    num_samples: int = 4000,
    seed: int = 42,
) -> StalenessStats:
    """Compute Kish ESS ratio, clip fraction, and P99 ratio under lag tau."""
    log_rs = _sample_log_ratios(
        tau,
        num_samples=num_samples,
        seq_len=seq_len,
        kl_per_token_per_step=kl_per_token_per_step,
        granularity=granularity,
        seed=seed,
    )
    ratios = [math.exp(max(-40.0, min(40.0, x))) for x in log_rs]
    n = len(ratios)
    sum_w = sum(ratios)
    sum_w2 = sum(r * r for r in ratios)
    ess_ratio = (sum_w * sum_w) / (n * sum_w2) if sum_w2 > 0 else 0.0

    clipped = sum(1 for r in ratios if r < (1.0 - eps_clip) or r > (1.0 + eps_clip))
    clip_pct = 100.0 * clipped / n
    s_ratios = sorted(ratios)
    p99 = s_ratios[min(n - 1, int(0.99 * n))]
    mean_r = sum_w / n
    var_r = sum((r - mean_r) ** 2 for r in ratios) / n
    kl_seq = kl_per_token_per_step * tau * seq_len

    return StalenessStats(
        tau=tau,
        granularity=granularity,
        mean_kl_seq=kl_seq,
        ess_ratio=ess_ratio,
        clip_frac_pct=clip_pct,
        ratio_p99=p99,
        ratio_std=math.sqrt(var_r),
    )


def compare_is_estimators(
    tau: int,
    *,
    num_samples: int = 4000,
    kl_per_token_per_step: float = 1.5e-3,
    seed: int = 42,
) -> list[EstimatorMetrics]:
    """Compare Naive IS, PPO Clip, Asymmetric DAPO Clip, and Truncated IS (V-trace/TIS)."""
    # Multi-token reasoning-step segment granularity (SEGMENT_CORR_LEN = 32 tokens)
    # where policy lag produces heavy-tailed ratios to stress-test IS estimators.
    rng = random.Random(seed + tau * 97)
    k_eff = kl_per_token_per_step * tau * SEGMENT_CORR_LEN
    mu = -k_eff
    sigma = math.sqrt(2.0 * k_eff) if k_eff > 0 else 0.0
    raw = [math.exp(max(-30.0, min(30.0, rng.gauss(mu, sigma)))) if tau > 0 else 1.0 for _ in range(num_samples)]

    def _summarize(name: str, weights: list[float], clipped_count: int) -> EstimatorMetrics:
        n = len(weights)
        mean_w = sum(weights) / n
        var_w = sum((w - mean_w) ** 2 for w in weights) / n
        sw = sum(weights)
        sw2 = sum(w * w for w in weights)
        ess = (sw * sw) / (n * sw2) if sw2 > 0 else 0.0
        bias_pct = abs(1.0 - mean_w) * 100.0
        snr = mean_w / math.sqrt(var_w + (1.0 - mean_w) ** 2 + 0.05)
        return EstimatorMetrics(
            name=name,
            tau=tau,
            ess_ratio=ess,
            weight_variance=var_w,
            clip_or_trunc_pct=100.0 * clipped_count / n,
            bias_proxy_pct=bias_pct,
            eff_grad_snr=snr,
        )

    out: list[EstimatorMetrics] = []
    out.append(_summarize("naive_is", raw, 0))

    w_ppo = [min(1.2, max(0.8, r)) for r in raw]
    c_ppo = sum(1 for r in raw if r < 0.8 or r > 1.2)
    out.append(_summarize("ppo_clip_0.2", w_ppo, c_ppo))

    w_dapo = [min(1.28, max(0.8, r)) for r in raw]
    c_dapo = sum(1 for r in raw if r < 0.8 or r > 1.28)
    out.append(_summarize("asym_clip_0.28", w_dapo, c_dapo))

    w_tis = [min(2.0, r) for r in raw]
    c_tis = sum(1 for r in raw if r > 2.0)
    out.append(_summarize("tis_vtrace_c2", w_tis, c_tis))

    return out


def simulate_staleness_control(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    total_gpus: int = 64,
    rollout_gpus: int = 48,
) -> list[dict[str, float]]:
    """Sweep staleness cap tau_max = 0 (sync), 1, 2, 4, 8, 16 to find Effective Goodput peak.

    Effective Goodput = Raw System Throughput (seq/s) * ESS_ratio(tau_avg).
    Tight tau_max throttles rollout producers (backpressure idle); loose tau_max
    maximizes raw seq/s but destroys statistical efficiency (ESS).
    """
    base = simulate_pool_split(model, gpu, total_gpus=total_gpus, rollout_gpus=rollout_gpus)
    sync_seq_s = base.system_seq_s / base.speedup_vs_sync
    max_async_seq_s = base.system_seq_s

    rows: list[dict[str, float]] = []
    for tau_max in (0, 1, 2, 4, 8, 16):
        if tau_max == 0:
            raw_seq_s = sync_seq_s
            tau_avg = 0.0
            ess = 1.0
        else:
            queue_eff = tau_max / (tau_max + 0.85)
            raw_seq_s = sync_seq_s + (max_async_seq_s - sync_seq_s) * queue_eff
            tau_avg = 0.65 * tau_max
            # Effective chunk ESS under bounded staleness (kl/tok/step=1.5e-3, BOUNDED_CHUNK_CORR_LEN=28).
            k_eff = 1.5e-3 * tau_avg * BOUNDED_CHUNK_CORR_LEN
            ess = math.exp(-2.0 * k_eff)

        eff_goodput = raw_seq_s * ess
        rows.append(
            {
                "tau_max": float(tau_max),
                "tau_avg": tau_avg,
                "raw_seq_s": raw_seq_s,
                "ess_ratio": ess,
                "eff_goodput_seq_s": eff_goodput,
                "gain_vs_sync": eff_goodput / sync_seq_s,
            }
        )
    return rows


def scenario_split_balance() -> list[PoolThroughputResult]:
    """Scenario 1: Rollout vs Trainer GPU split on 64xH100 for Qwen3.8-27B."""
    m = MODELS["qwen3.8-27b"]
    g = GPUS["h100-80g"]
    print("\n=== Scenario 1: 64xH100 Decoupled Pool Split vs Sync Baseline (Qwen3.8-27B) ===")
    header = (
        f"{'Split (R:T)':<13} {'Gen(seq/s)':>11} {'Train(seq/s)':>13} {'Sys(seq/s)':>11} "
        f"{'R-Util%':>8} {'T-Util%':>8} {'Cluster%':>9} {'vs Sync':>8}"
    )
    print(header)
    print("-" * len(header))
    results: list[PoolThroughputResult] = []
    for r_gpus in (56, 48, 40, 32, 24):
        res = simulate_pool_split(m, g, total_gpus=64, rollout_gpus=r_gpus)
        results.append(res)
        print(
            f"{r_gpus:>2d}R : {64 - r_gpus:<2d}T     {res.gen_rate_seq_s:>11.2f} "
            f"{res.train_rate_seq_s:>13.2f} {res.system_seq_s:>11.2f} "
            f"{res.rollout_util_pct:>7.1f}% {res.train_util_pct:>7.1f}% "
            f"{res.cluster_util_pct:>8.1f}% {res.speedup_vs_sync:>7.2f}x"
        )
    return results


def scenario_staleness_ess() -> list[StalenessStats]:
    """Scenario 2: Token-level vs Sequence-level ESS collapse across staleness tau."""
    print("\n=== Scenario 2: Policy Staleness vs ESS Collapse (L=2048, KL/tok/step=1.5e-3) ===")
    header = (
        f"{'Tau':>4} {'Granularity':<10} {'SeqKL':>7} {'ESS/N':>8} "
        f"{'Clip%':>7} {'RatioP99':>10} {'RatioStd':>10}"
    )
    print(header)
    print("-" * len(header))
    out: list[StalenessStats] = []
    for gran in ("token", "sequence"):
        for tau in (0, 1, 2, 4, 8, 16):
            st = evaluate_staleness(tau, granularity=gran)
            out.append(st)
            print(
                f"{st.tau:>4d} {st.granularity:<10} {st.mean_kl_seq:>7.2f} "
                f"{st.ess_ratio:>8.3f} {st.clip_frac_pct:>6.1f}% "
                f"{st.ratio_p99:>10.2f} {st.ratio_std:>10.2f}"
            )
    return out


def scenario_is_correction() -> list[EstimatorMetrics]:
    """Scenario 3: Compare 4 off-policy IS correction methods at tau=4 and tau=8."""
    print("\n=== Scenario 3: Off-Policy IS Correction Comparison (tau=4 and tau=8) ===")
    header = (
        f"{'Tau':>4} {'Estimator':<16} {'ESS/N':>7} {'Var(w)':>9} "
        f"{'Clip/Tr%':>9} {'Bias%':>7} {'GradSNR':>8}"
    )
    print(header)
    print("-" * len(header))
    out: list[EstimatorMetrics] = []
    for tau in (4, 8):
        for em in compare_is_estimators(tau):
            out.append(em)
            print(
                f"{em.tau:>4d} {em.name:<16} {em.ess_ratio:>7.3f} {em.weight_variance:>9.4f} "
                f"{em.clip_or_trunc_pct:>8.1f}% {em.bias_proxy_pct:>6.2f}% {em.eff_grad_snr:>8.3f}"
            )
    return out


def scenario_staleness_control() -> list[dict[str, float]]:
    """Scenario 4: Closed-loop staleness cap sweep finding Effective Goodput peak."""
    m = MODELS["qwen3.8-27b"]
    g = GPUS["h100-80g"]
    rows = simulate_staleness_control(m, g, total_gpus=64, rollout_gpus=40)
    print("\n=== Scenario 4: Staleness Cap Control at 40R:24T (Raw Throughput vs Effective Goodput) ===")
    header = (
        f"{'TauMax':>7} {'AvgTau':>7} {'Raw(seq/s)':>11} {'ESS/N':>8} "
        f"{'EffGoodput':>11} {'GainVsSync':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{int(r['tau_max']):>7d} {r['tau_avg']:>7.2f} {r['raw_seq_s']:>11.2f} "
            f"{r['ess_ratio']:>8.3f} {r['eff_goodput_seq_s']:>11.2f} {r['gain_vs_sync']:>10.2f}x"
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-12 Asynchronous Off-Policy RL Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "split_balance", "staleness_ess", "is_correction", "staleness_control"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "split_balance"):
        scenario_split_balance()
    if args.scenario in ("all", "staleness_ess"):
        scenario_staleness_ess()
    if args.scenario in ("all", "is_correction"):
        scenario_is_correction()
    if args.scenario in ("all", "staleness_control"):
        scenario_staleness_control()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
