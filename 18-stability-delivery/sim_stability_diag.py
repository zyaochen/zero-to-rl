#!/usr/bin/env python3
"""RL training stability diagnostics, precision parity, determinism, and 12-fault triage simulator.

Covers:
  1. precision: Rollout vs Trainer logprob mismatch across BF16/FP8 & Dense/MoE and IS correction.
  2. determinism: Non-deterministic reduction drift vs deterministic replay & checkpoint resume parity.
  3. faults: 12-class high-frequency RL failure diagnostic catalog & deterministic telemetry triage.
  4. readiness: 16-item production launch gate scorecard across 3 candidate RL release builds.

Pure Python 3.10+ standard library. References common/rl_specs.py for model parameter context.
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
class PrecisionMismatchRow:
    config: str
    seq_len: int
    mean_abs_dlogp: float
    p99_abs_dlogp: float
    seq_is_ratio_p99: float
    uncorrected_clip_pct: float
    tis_cap_hit_pct: float
    tis_corrected_bias: float


def simulate_precision_parity(
    seed: int = 18,
    n_seqs: int = 200,
    tis_cap: float = 2.0,
) -> list[PrecisionMismatchRow]:
    """Simulate rollout-vs-trainer logprob drift across dtype/architecture/length regimes.

    Models per-token logprob difference d_i = log pi_train(y_i) - log pi_rollout(y_i)
    with martingale drift (-0.5 * sigma^2) so E[exp(d_i)] = 1.0 under y_i ~ pi_rollout,
    plus sparse heavy-tailed MoE router-flip spikes. Truncated Importance Sampling
    w_i = min(tis_cap, exp(d_i)) is applied PER TOKEN so cap=2.0 actively clips tail
    router-flip tokens rather than averaging them away at the sequence level.
    """
    rng = random.Random(seed)
    # (label, model_key, seq_len, tok_sigma, router_flip_prob, flip_sigma)
    configs = [
        ("Dense BF16/BF16 (Qwen3-8B)", "qwen3-8b", 1024, 0.0018, 0.0000, 0.00),
        ("Dense BF16/BF16 (Qwen3-8B)", "qwen3-8b", 8192, 0.0018, 0.0000, 0.00),
        ("Dense FP8/BF16 (Llama-3-70B)", "llama3-70b", 4096, 0.0065, 0.0010, 0.14),
        ("Dense FP8/BF16 (Llama-3-70B)", "llama3-70b", 8192, 0.0065, 0.0010, 0.14),
        ("MoE BF16/BF16 (DeepSeek-V3)", "deepseek-v3-671b", 4096, 0.0052, 0.0040, 0.25),
        ("MoE FP8/BF16 (DeepSeek-V3)", "deepseek-v3-671b", 8192, 0.0100, 0.0065, 0.34),
    ]

    rows: list[PrecisionMismatchRow] = []
    sample_toks = 256
    for label, mkey, seq_len, tok_sigma, router_flip_prob, flip_sigma in configs:
        _ = MODELS[mkey]
        # Subsample 256 positions per sequence and scale sum std by sqrt(seq_len / 256)
        scale = math.sqrt(seq_len / sample_toks)
        base_mu = -0.5 * tok_sigma * tok_sigma
        flip_mu = -0.5 * flip_sigma * flip_sigma
        tok_abs: list[float] = []
        seq_ratios: list[float] = []
        uncorrected_clipped = 0
        tis_weights: list[float] = []
        cap_hits = 0
        total_toks = n_seqs * sample_toks

        for _ in range(n_seqs):
            s_dlogp = 0.0
            for _ in range(sample_toks):
                d = rng.gauss(base_mu, tok_sigma)
                if router_flip_prob > 0.0 and rng.random() < router_flip_prob:
                    d += rng.gauss(flip_mu, flip_sigma)
                tok_abs.append(abs(d))
                s_dlogp += d
                # Per-token Truncated Importance Sampling: w_i = min(C, exp(d_i))
                r_i = math.exp(min(6.0, max(-6.0, d)))
                if r_i > tis_cap:
                    cap_hits += 1
                    w_i = tis_cap
                else:
                    w_i = r_i
                tis_weights.append(w_i)
            total_dlogp = s_dlogp * scale
            ratio = math.exp(min(10.0, max(-10.0, total_dlogp)))
            seq_ratios.append(ratio)
            if ratio > 1.2 or ratio < 0.8:
                uncorrected_clipped += 1

        tok_abs.sort()
        seq_ratios.sort()
        mean_abs = sum(tok_abs) / len(tok_abs)
        p99_abs = tok_abs[int(0.99 * len(tok_abs))]
        ratio_p99 = seq_ratios[int(0.99 * len(seq_ratios))]
        clip_pct = uncorrected_clipped / n_seqs * 100.0
        cap_hit_pct = cap_hits / total_toks * 100.0
        tis_bias = abs((sum(tis_weights) / len(tis_weights)) - 1.0)

        rows.append(
            PrecisionMismatchRow(
                config=label,
                seq_len=seq_len,
                mean_abs_dlogp=round(mean_abs, 5),
                p99_abs_dlogp=round(p99_abs, 4),
                seq_is_ratio_p99=round(ratio_p99, 2),
                uncorrected_clip_pct=round(clip_pct, 1),
                tis_cap_hit_pct=round(cap_hit_pct, 3),
                tis_corrected_bias=round(tis_bias, 5),
            )
        )
    return rows


@dataclass(frozen=True)
class DeterminismAuditRow:
    mode: str
    step_10_kl_diff: float
    step_50_reward_diff: float
    resume_loss_delta: float
    throughput_overhead_pct: float
    bitwise_repro: bool


def simulate_determinism_audit(
    seed: int = 18,
    steps: int = 50,
    resume_step: int = 25,
    trials: int = 60,
) -> list[DeterminismAuditRow]:
    """Simulate paired RL runs & mid-run checkpoint resume across 4 determinism tiers."""
    # (mode, reduce_sigma, batch_order_sigma, resume_state_sigma, kernel_overhead_pct)
    specs = (
        ("Default Async (Non-Det Reduce)", 0.00060, 0.00065, 0.0260, 0.0),
        ("Fixed Seed Only (Unpinned Batch)", 0.00032, 0.00024, 0.0105, 0.5),
        ("Det-Reduce + Data-Shard RNG", 0.000020, 0.00000, 0.0005, 4.8),
        ("Full Bitwise (CUBLAS Det + Pin)", 0.000000, 0.00000, 0.0000, 11.5),
    )
    rows: list[DeterminismAuditRow] = []
    for mode, red_sigma, batch_sigma, resume_sigma, ovhd_pct in specs:
        rng = random.Random(seed)
        step_sigma = math.hypot(red_sigma, batch_sigma)
        kl10_diffs: list[float] = []
        rew_end_diffs: list[float] = []
        resume_diffs: list[float] = []

        for _ in range(trials):
            kl_a = kl_b = 0.015
            rew_a = rew_b = 0.300
            loss_a = loss_res = 0.850
            for s in range(1, steps + 1):
                base_gain = 0.006 * math.exp(-s / 40.0)
                if step_sigma == 0.0:
                    eps_a = eps_b = 0.0
                else:
                    eps_a = rng.gauss(0.0, step_sigma)
                    eps_b = rng.gauss(0.0, step_sigma)
                # Coupled KL & reward dynamics under identical hyperparameters
                kl_a = max(0.0, kl_a * 1.035 + 0.0005 + eps_a)
                kl_b = max(0.0, kl_b * 1.035 + 0.0005 + eps_b)
                rew_a += base_gain + 0.09 * (kl_a - 0.015) + eps_a * 1.8
                rew_b += base_gain + 0.09 * (kl_b - 0.015) + eps_b * 1.8
                loss_a = max(0.05, loss_a * 0.985 + abs(eps_a))

                if s == min(10, steps):
                    kl10_diffs.append(abs(kl_a - kl_b))
                if s == resume_step:
                    jump = abs(rng.gauss(0.0, resume_sigma)) if resume_sigma > 0.0 else 0.0
                    loss_res = loss_a + jump
                elif s == resume_step + 1:
                    eps_r = rng.gauss(0.0, step_sigma) if step_sigma > 0.0 else 0.0
                    loss_res = max(0.05, loss_res * 0.985 + abs(eps_r))
                    resume_diffs.append(abs(loss_res - loss_a))
            rew_end_diffs.append(abs(rew_a - rew_b))

        kl10 = round(sum(kl10_diffs) / max(1, len(kl10_diffs)), 4)
        rew50 = round(sum(rew_end_diffs) / max(1, len(rew_end_diffs)), 3)
        res_delta = round(sum(resume_diffs) / max(1, len(resume_diffs)), 4)
        bitwise = kl10 == 0.0 and rew50 == 0.0 and res_delta == 0.0
        rows.append(
            DeterminismAuditRow(
                mode=mode,
                step_10_kl_diff=kl10,
                step_50_reward_diff=rew50,
                resume_loss_delta=res_delta,
                throughput_overhead_pct=ovhd_pct,
                bitwise_repro=bitwise,
            )
        )
    return rows


@dataclass(frozen=True)
class FaultSignature:
    code: str
    name: str
    category: str
    severity: str
    primary_symptom: str
    root_cause: str
    immediate_action: str


FAULT_CATALOG: tuple[FaultSignature, ...] = (
    FaultSignature(
        code="F01",
        name="Rollout-Trainer Logprob Mismatch",
        category="Precision",
        severity="P0",
        primary_symptom="IS ratio P99 > 2.5 at step 1, high initial clip fraction",
        root_cause="FP8 rollout vs BF16 trainer numerics or MoE routing mismatch",
        immediate_action="Enable token-level TIS (cap=2.0) and BF16 lm_head / router",
    ),
    FaultSignature(
        code="F02",
        name="Environment Token Loss Mask Leak",
        category="Data/Mask",
        severity="P0",
        primary_symptom="Rapid KL jump + policy outputs raw stdout / traceback text",
        root_cause="loss_mask=1 accidentally set on tool observation or prompt tokens",
        immediate_action="Assert loss_mask==0 on all non-assistant spans in data collator",
    ),
    FaultSignature(
        code="F03",
        name="Weight-Sync Stale Version Skew",
        category="Distributed",
        severity="P0",
        primary_symptom="Step-to-step KL oscillates wildly; subset of workers stale",
        root_cause="NCCL broadcast skipped a rollout replica or async barrier race",
        immediate_action="Attach monotonic weight_version checksum to every rollout batch",
    ),
    FaultSignature(
        code="F04",
        name="Long-Tail KV Cache OOM Spike",
        category="Memory",
        severity="P1",
        primary_symptom="Rollout engine preempts or OOMs when mean length crosses 6k",
        root_cause="Unbounded prompt+response concurrency without KV watermark reserve",
        immediate_action="Cap max_num_batched_tokens and reserve 18% KV safety headroom",
    ),
    FaultSignature(
        code="F05",
        name="NCCL Collective Timeout / Straggler",
        category="Network",
        severity="P0",
        primary_symptom="Watchdog timeout 1800s in all_reduce or weight broadcast",
        root_cause="Single degraded IB HCA / PCIe link or uneven DP microbatch length",
        immediate_action="Run dynamic sequence-length packing and ib_write_bw preflight",
    ),
    FaultSignature(
        code="F06",
        name="FP8/BF16 Gradient Underflow or NaN",
        category="Precision",
        severity="P0",
        primary_symptom="grad_norm jumps to Inf/NaN, optimizer skips consecutive steps",
        root_cause="Unscaled high-advantage outlier or missing FP32 master/loss cast",
        immediate_action="Force FP32 log_softmax/KL, clip advantages to [-5, 5], grad_clip=1.0",
    ),
    FaultSignature(
        code="F07",
        name="Zero-Std Group Advantage Division",
        category="Algorithm",
        severity="P1",
        primary_symptom="Loss spikes on easy/hard prompts where all G rewards match",
        root_cause="Dividing (r - mean) by std without eps or empty-variance group filter",
        immediate_action="Use dynamic sampling filter (DAPO) or Dr.GRPO std-free baseline",
    ),
    FaultSignature(
        code="F08",
        name="Reference Policy Unfrozen / Drift",
        category="Algorithm",
        severity="P0",
        primary_symptom="Reported KL stays near 0.000 while outputs diverge from SFT",
        root_cause="ref_model shares parameter tensor storage with actor optimizer",
        immediate_action="Verify SHA-256 weight digest of ref_model every 50 steps",
    ),
    FaultSignature(
        code="F09",
        name="Chat-Template / Special Token Drift",
        category="Data/Mask",
        severity="P1",
        primary_symptom="Eval score drops 15pt+ right after RL step 1 despite normal loss",
        root_cause="Rollout engine applies different EOS/think tags than trainer tokenizer",
        immediate_action="Pass raw token_ids (never re-tokenize strings) from rollout to trainer",
    ),
    FaultSignature(
        code="F10",
        name="Sandbox Zombie & FD Leak Cascade",
        category="Sandbox",
        severity="P1",
        primary_symptom="Rollout step wall time grows linearly after 4 hours, host OOM",
        root_cause="Timed-out tool subprocesses leave orphan PIDs and overlayfs mounts",
        immediate_action="Enforce cgroup v2 pids.max + reaper daemon + hard VM TTL",
    ),
    FaultSignature(
        code="F11",
        name="Async Checkpoint Tear / Resume Divergence",
        category="Storage",
        severity="P1",
        primary_symptom="Loss jumps sharply after job preemption and resume",
        root_cause="Async save overwrote optimizer shard or skipped dataloader cursor",
        immediate_action="Atomic rename manifest + save RNG/dataloader state + resume parity test",
    ),
    FaultSignature(
        code="F12",
        name="Reward Server Tail-Latency Cascade",
        category="Serving",
        severity="P1",
        primary_symptom="GPU utilization collapses to <20% while waiting for RM RPC",
        root_cause="Synchronous reward RPC head-of-line blocks rollout completion queue",
        immediate_action="Batch async RM calls with per-item circuit breaker & local cache",
    ),
)


def triage_telemetry(
    *,
    is_ratio_p99: float = 1.15,
    env_mask_leak_pct: float = 0.0,
    weight_version_skew: int = 0,
    grad_nan_count: int = 0,
    ref_digest_changed: bool = False,
    sandbox_zombie_rate: float = 0.0,
) -> list[str]:
    """Deterministically map observable telemetry anomalies to fault codes F01..F12."""
    hits: list[str] = []
    if is_ratio_p99 > 2.0:
        hits.append("F01")
    if env_mask_leak_pct > 0.0:
        hits.append("F02")
    if weight_version_skew > 0:
        hits.append("F03")
    if grad_nan_count > 0:
        hits.append("F06")
    if ref_digest_changed:
        hits.append("F08")
    if sandbox_zombie_rate > 0.5:
        hits.append("F10")
    return hits


@dataclass(frozen=True)
class BuildMetrics:
    build_id: str
    # Module A: Data & Mask (A1 P0, A2 P0, A3 P1, A4 P1)
    token_ids_passthrough: bool
    env_loss_mask_zero: bool
    chat_template_eos_aligned: bool
    zero_std_group_filter: bool
    # Module B: Precision & Algorithm (B1 P0, B2 P0, B3 P0, B4 P0)
    max_dlogp: float
    fp32_k3_kl_non_negative: bool
    ref_model_sha256_frozen: bool
    grad_clip_adv_bounds: bool
    # Module C: Distributed & Resilience (C1 P0, C2 P0, C3 P0, C4 P1)
    ib_write_bw_preflight: bool
    weight_version_monotonic: bool
    resume_delta: float
    rollback_rto_min: float
    # Module D: Sandbox & Collapse Guard (D1 P1, D2 P1, D3 P0, D4 P1)
    zombie_leak_pct: float
    sandbox_pool_hit_pct: float
    async_gold_eval_online: bool
    hysteresis_guard_zero_fp: bool


@dataclass(frozen=True)
class ReadinessBuildScore:
    build_id: str
    passed_checks: int
    total_checks: int
    p0_blockers: int
    max_dlogp: float
    resume_delta: float
    zombie_leak_pct: float
    rollback_rto_min: float
    verdict: str


def score_build(m: BuildMetrics) -> ReadinessBuildScore:
    """Evaluate a candidate build against all 16 quantitative production gates."""
    gate_results: tuple[tuple[str, str, bool], ...] = (
        # A. Data & Mask
        ("A1", "P0", m.token_ids_passthrough),
        ("A2", "P0", m.env_loss_mask_zero),
        ("A3", "P1", m.chat_template_eos_aligned),
        ("A4", "P1", m.zero_std_group_filter),
        # B. Precision & Algorithm
        ("B1", "P0", m.max_dlogp < 0.01),
        ("B2", "P0", m.fp32_k3_kl_non_negative),
        ("B3", "P0", m.ref_model_sha256_frozen),
        ("B4", "P0", m.grad_clip_adv_bounds),
        # C. Distributed & Resilience (C3 resume parity is P0 to block F11 silent corruption)
        ("C1", "P0", m.ib_write_bw_preflight),
        ("C2", "P0", m.weight_version_monotonic),
        ("C3", "P0", m.resume_delta < 0.001),
        ("C4", "P1", m.rollback_rto_min <= 5.0),
        # D. Sandbox & Collapse Guard
        ("D1", "P1", m.zombie_leak_pct <= 0.1),
        ("D2", "P1", m.sandbox_pool_hit_pct >= 98.0),
        ("D3", "P0", m.async_gold_eval_online),
        ("D4", "P1", m.hysteresis_guard_zero_fp),
    )
    total = len(gate_results)
    passed = sum(1 for _, _, ok in gate_results if ok)
    p0_blockers = sum(1 for _, sev, ok in gate_results if sev == "P0" and not ok)
    verdict = "GO" if (p0_blockers == 0 and passed == total) else "NO-GO"
    return ReadinessBuildScore(
        build_id=m.build_id,
        passed_checks=passed,
        total_checks=total,
        p0_blockers=p0_blockers,
        max_dlogp=m.max_dlogp,
        resume_delta=m.resume_delta,
        zombie_leak_pct=m.zombie_leak_pct,
        rollback_rto_min=m.rollback_rto_min,
        verdict=verdict,
    )


def evaluate_readiness_gates() -> list[ReadinessBuildScore]:
    """Score 3 candidate RL release builds against 16 quantitative production gates."""
    candidates = (
        # rc-01 fails 3 P0 (A2 env mask, B1 max_dlogp=0.0480, C3 resume_delta=0.0190)
        # and 2 P1 (C4 RTO=28.0m, D1 zombie=2.40%) -> 11/16, 3 P0
        BuildMetrics(
            build_id="rc-01-baseline",
            token_ids_passthrough=True,
            env_loss_mask_zero=False,
            chat_template_eos_aligned=True,
            zero_std_group_filter=True,
            max_dlogp=0.0480,
            fp32_k3_kl_non_negative=True,
            ref_model_sha256_frozen=True,
            grad_clip_adv_bounds=True,
            ib_write_bw_preflight=True,
            weight_version_monotonic=True,
            resume_delta=0.0190,
            rollback_rto_min=28.0,
            zombie_leak_pct=2.40,
            sandbox_pool_hit_pct=98.5,
            async_gold_eval_online=True,
            hysteresis_guard_zero_fp=True,
        ),
        # rc-02 fixes A2 & B1 (0.0085 < 0.01), still fails 1 P0 (C3 resume_delta=0.0032)
        # and 2 P1 (C4 RTO=14.0m, D1 zombie=0.90%) -> 13/16, 1 P0
        BuildMetrics(
            build_id="rc-02-precision-fix",
            token_ids_passthrough=True,
            env_loss_mask_zero=True,
            chat_template_eos_aligned=True,
            zero_std_group_filter=True,
            max_dlogp=0.0085,
            fp32_k3_kl_non_negative=True,
            ref_model_sha256_frozen=True,
            grad_clip_adv_bounds=True,
            ib_write_bw_preflight=True,
            weight_version_monotonic=True,
            resume_delta=0.0032,
            rollback_rto_min=14.0,
            zombie_leak_pct=0.90,
            sandbox_pool_hit_pct=99.0,
            async_gold_eval_online=True,
            hysteresis_guard_zero_fp=True,
        ),
        # rc-03 passes all 16 gates (0 P0, 0 P1) -> 16/16 GO
        BuildMetrics(
            build_id="rc-03-prod-ready",
            token_ids_passthrough=True,
            env_loss_mask_zero=True,
            chat_template_eos_aligned=True,
            zero_std_group_filter=True,
            max_dlogp=0.0042,
            fp32_k3_kl_non_negative=True,
            ref_model_sha256_frozen=True,
            grad_clip_adv_bounds=True,
            ib_write_bw_preflight=True,
            weight_version_monotonic=True,
            resume_delta=0.0003,
            rollback_rto_min=4.5,
            zombie_leak_pct=0.05,
            sandbox_pool_hit_pct=99.4,
            async_gold_eval_online=True,
            hysteresis_guard_zero_fp=True,
        ),
    )
    return [score_build(c) for c in candidates]


def _print_precision(rows: list[PrecisionMismatchRow]) -> None:
    print("\n=== Scenario 1: Rollout vs Trainer Precision Parity & TIS Correction ===")
    print(
        f"{'Config':<32} {'Seq':>5} {'Mean|dLP|':>10} {'P99|dLP|':>9} "
        f"{'SeqIS P99':>10} {'Clip%':>7} {'CapHit%':>8} {'TIS Bias':>9}"
    )
    for r in rows:
        print(
            f"{r.config:<32} {r.seq_len:>5d} {r.mean_abs_dlogp:>10.5f} {r.p99_abs_dlogp:>9.4f} "
            f"{r.seq_is_ratio_p99:>10.2f} {r.uncorrected_clip_pct:>6.1f}% "
            f"{r.tis_cap_hit_pct:>7.3f}% {r.tis_corrected_bias:>9.5f}"
        )


def _print_determinism(rows: list[DeterminismAuditRow]) -> None:
    print("\n=== Scenario 2: Determinism & Checkpoint Resume Parity Audit ===")
    print(
        f"{'Mode':<34} {'KL@10':>8} {'Rew@50':>8} {'ResumeD':>9} {'Ovhd%':>7} {'Bitwise':>8}"
    )
    for r in rows:
        bw = "YES" if r.bitwise_repro else "NO"
        print(
            f"{r.mode:<34} {r.step_10_kl_diff:>8.4f} {r.step_50_reward_diff:>8.3f} "
            f"{r.resume_loss_delta:>9.4f} {r.throughput_overhead_pct:>6.1f}% {bw:>8}"
        )


def _print_faults() -> None:
    print(f"\n=== Scenario 3: 12-Class High-Frequency RL Fault Catalog ({len(FAULT_CATALOG)} classes) ===")
    print(f"{'Code':<5} {'Sev':<4} {'Category':<12} {'Fault Name':<36} {'Immediate Action'}")
    for f in FAULT_CATALOG:
        print(f"{f.code:<5} {f.severity:<4} {f.category:<12} {f.name:<36} {f.immediate_action}")
    sample_hits = triage_telemetry(is_ratio_p99=3.4, env_mask_leak_pct=12.0, sandbox_zombie_rate=1.8)
    print(f"Sample telemetry triage hits -> {sample_hits}")


def _print_readiness(rows: list[ReadinessBuildScore]) -> None:
    print("\n=== Scenario 4: 16-Gate Production Launch Readiness Scorecard ===")
    print(
        f"{'Build ID':<22} {'Pass':>6} {'P0':>4} {'Max|dLP|':>9} "
        f"{'ResumeD':>8} {'Zombie%':>8} {'RTO(m)':>7} {'Verdict':>8}"
    )
    for r in rows:
        pass_s = f"{r.passed_checks}/{r.total_checks}"
        print(
            f"{r.build_id:<22} {pass_s:>6} {r.p0_blockers:>4d} {r.max_dlogp:>9.4f} "
            f"{r.resume_delta:>8.4f} {r.zombie_leak_pct:>7.2f}% {r.rollback_rto_min:>7.1f} "
            f"{r.verdict:>8}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL training stability & readiness simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "precision", "determinism", "faults", "readiness"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "precision"):
        _print_precision(simulate_precision_parity())
    if args.scenario in ("all", "determinism"):
        _print_determinism(simulate_determinism_audit())
    if args.scenario in ("all", "faults"):
        _print_faults()
    if args.scenario in ("all", "readiness"):
        _print_readiness(evaluate_readiness_gates())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
