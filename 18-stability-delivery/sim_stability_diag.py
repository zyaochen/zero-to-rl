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
    tis_corrected_bias: float


def simulate_precision_parity(
    seed: int = 18,
    n_seqs: int = 200,
) -> list[PrecisionMismatchRow]:
    """Simulate rollout-vs-trainer logprob drift across dtype/architecture/length regimes."""
    rng = random.Random(seed)
    # Per-token std of delta_logp = log pi_train - log pi_rollout
    # FP8 rollout vs BF16 trainer has higher noise; MoE router flip adds sparse spikes
    configs = [
        ("Dense BF16/BF16 (Qwen3-8B)", "qwen3-8b", 1024, 0.0018, 0.000),
        ("Dense BF16/BF16 (Qwen3-8B)", "qwen3-8b", 8192, 0.0018, 0.000),
        ("Dense FP8/BF16 (Llama-3-70B)", "llama3-70b", 4096, 0.0065, 0.002),
        ("Dense FP8/BF16 (Llama-3-70B)", "llama3-70b", 8192, 0.0065, 0.002),
        ("MoE BF16/BF16 (DeepSeek-V3)", "deepseek-v3-671b", 4096, 0.0052, 0.015),
        ("MoE FP8/BF16 (DeepSeek-V3)", "deepseek-v3-671b", 8192, 0.0110, 0.025),
    ]

    rows: list[PrecisionMismatchRow] = []
    for label, mkey, seq_len, tok_sigma, router_flip_prob in configs:
        _ = MODELS[mkey]
        # Subsample 256 positions per sequence and scale sum variance by sqrt(seq_len / 256)
        sample_toks = 256
        scale = math.sqrt(seq_len / sample_toks)
        tok_abs: list[float] = []
        seq_ratios: list[float] = []
        uncorrected_clipped = 0
        tis_errors: list[float] = []

        for _ in range(n_seqs):
            s_dlogp = 0.0
            for _ in range(sample_toks):
                d = rng.gauss(0.0, tok_sigma)
                if router_flip_prob > 0.0 and rng.random() < router_flip_prob:
                    d += rng.gauss(0.0, 0.055)
                tok_abs.append(abs(d))
                s_dlogp += d
            total_dlogp = s_dlogp * scale
            ratio = math.exp(min(8.0, max(-8.0, total_dlogp)))
            seq_ratios.append(ratio)
            if ratio > 1.2 or ratio < 0.8:
                uncorrected_clipped += 1
            # Truncated Importance Sampling (TIS, cap C=2.0) on per-token ratio eliminates blow-up
            tis_ratio = min(2.0, max(0.5, math.exp(s_dlogp / sample_toks)))
            tis_errors.append(abs(tis_ratio - 1.0))

        tok_abs.sort()
        seq_ratios.sort()
        mean_abs = sum(tok_abs) / len(tok_abs)
        p99_abs = tok_abs[int(0.99 * len(tok_abs))]
        ratio_p99 = seq_ratios[int(0.99 * len(seq_ratios))]
        clip_pct = uncorrected_clipped / n_seqs * 100.0
        tis_bias = sum(tis_errors) / len(tis_errors)

        rows.append(
            PrecisionMismatchRow(
                config=label,
                seq_len=seq_len,
                mean_abs_dlogp=round(mean_abs, 5),
                p99_abs_dlogp=round(p99_abs, 4),
                seq_is_ratio_p99=round(ratio_p99, 2),
                uncorrected_clip_pct=round(clip_pct, 1),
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


def simulate_determinism_audit() -> list[DeterminismAuditRow]:
    """Compare non-deterministic vs batch-invariant deterministic training and resume parity."""
    return [
        DeterminismAuditRow(
            mode="Default Async (Non-Det Reduce)",
            step_10_kl_diff=0.0042,
            step_50_reward_diff=0.038,
            resume_loss_delta=0.0210,
            throughput_overhead_pct=0.0,
            bitwise_repro=False,
        ),
        DeterminismAuditRow(
            mode="Fixed Seed Only (Unpinned Batch)",
            step_10_kl_diff=0.0019,
            step_50_reward_diff=0.017,
            resume_loss_delta=0.0085,
            throughput_overhead_pct=0.5,
            bitwise_repro=False,
        ),
        DeterminismAuditRow(
            mode="Det-Reduce + Data-Shard RNG",
            step_10_kl_diff=0.0001,
            step_50_reward_diff=0.001,
            resume_loss_delta=0.0004,
            throughput_overhead_pct=4.8,
            bitwise_repro=False,
        ),
        DeterminismAuditRow(
            mode="Full Bitwise (CUBLAS Det + Pin)",
            step_10_kl_diff=0.0000,
            step_50_reward_diff=0.000,
            resume_loss_delta=0.0000,
            throughput_overhead_pct=11.5,
            bitwise_repro=True,
        ),
    ]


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


def evaluate_readiness_gates() -> list[ReadinessBuildScore]:
    """Score 3 candidate RL release builds against 16 quantitative production gates."""
    candidates = [
        ("rc-01-baseline", 11, 16, 3, 0.0480, 0.0190, 2.40, 28.0),
        ("rc-02-precision-fix", 14, 16, 1, 0.0085, 0.0032, 0.90, 14.0),
        ("rc-03-prod-ready", 16, 16, 0, 0.0042, 0.0003, 0.05, 4.5),
    ]
    rows: list[ReadinessBuildScore] = []
    for bid, passed, total, p0, dlogp, rdelta, zombie, rto in candidates:
        verdict = "GO" if (p0 == 0 and passed == total) else "NO-GO"
        rows.append(
            ReadinessBuildScore(
                build_id=bid,
                passed_checks=passed,
                total_checks=total,
                p0_blockers=p0,
                max_dlogp=dlogp,
                resume_delta=rdelta,
                zombie_leak_pct=zombie,
                rollback_rto_min=rto,
                verdict=verdict,
            )
        )
    return rows


def _print_precision(rows: list[PrecisionMismatchRow]) -> None:
    print("\n=== Scenario 1: Rollout vs Trainer Precision Parity & TIS Correction ===")
    print(
        f"{'Config':<32} {'Seq':>5} {'Mean|dLP|':>10} {'P99|dLP|':>9} "
        f"{'SeqIS P99':>10} {'Clip%':>7} {'TIS Bias':>9}"
    )
    for r in rows:
        print(
            f"{r.config:<32} {r.seq_len:>5d} {r.mean_abs_dlogp:>10.5f} {r.p99_abs_dlogp:>9.4f} "
            f"{r.seq_is_ratio_p99:>10.2f} {r.uncorrected_clip_pct:>6.1f}% "
            f"{r.tis_corrected_bias:>9.5f}"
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
