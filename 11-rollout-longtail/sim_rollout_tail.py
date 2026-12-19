#!/usr/bin/env python3
"""Long-tail rollout bubble and continuous batching simulator for RL-11.

Models heavy-tail response length distributions (truncated Pareto / log-normal),
roofline-grounded decode latency during synchronous drain, oversample+abort,
partial rollout (pause/resume with refill), and multi-replica load imbalance.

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

HBM_DECODE_EFF = 0.72
COMPUTE_DECODE_EFF = 0.55


@dataclass(frozen=True)
class LengthStats:
    """Summary statistics of a generated rollout response length batch."""

    count: int
    mean: float
    p50: float
    p95: float
    p99: float
    max_len: int
    max_to_mean: float
    token_bubble_pct: float


@dataclass(frozen=True)
class RolloutStrategyResult:
    """Outcome of executing a rollout scheduling policy on one RL step."""

    strategy: str
    wall_time_s: float
    completed_tokens: int
    wasted_tokens: int
    eff_tok_per_s_gpu: float
    bubble_pct: float
    long_survival_pct: float


def sample_heavy_tail_lengths(
    count: int,
    *,
    min_len: int = 256,
    scale: float = 1600.0,
    alpha: float = 1.65,
    max_len: int = 32768,
    seed: int = 42,
) -> list[int]:
    """Sample heavy-tail reasoning response lengths from a truncated Lomax/Pareto law.

    With scale=1600, alpha=1.65, max_len=32768:
      median ~1.1k, mean ~2.4k-2.8k, P95 ~9k, P99 ~20k+, max hits 16k-32k.
    """
    if count < 1:
        raise ValueError("count must be >= 1")
    if max_len <= min_len:
        raise ValueError("max_len must be > min_len")
    rng = random.Random(seed)
    lengths: list[int] = []
    for _ in range(count):
        u = max(1e-9, rng.random())
        # Lomax (Pareto Type II): scale * (u^(-1/alpha) - 1)
        val = min_len + scale * (u ** (-1.0 / alpha) - 1.0)
        lengths.append(min(max_len, max(min_len, round(val))))
    return lengths


def summarize_lengths(lengths: list[int]) -> LengthStats:
    """Compute quantiles and theoretical sync-barrier token bubble."""
    if not lengths:
        raise ValueError("lengths must be non-empty")
    s = sorted(lengths)
    n = len(s)
    mean = sum(s) / n

    def _pct(q: float) -> float:
        idx = min(n - 1, max(0, math.ceil(q * n) - 1))
        return float(s[idx])

    max_l = s[-1]
    # If all n slots hold until max_l, unused slot-steps fraction = 1 - mean / max_l.
    bubble = 100.0 * (1.0 - mean / max_l) if max_l > 0 else 0.0
    return LengthStats(
        count=n,
        mean=mean,
        p50=_pct(0.50),
        p95=_pct(0.95),
        p99=_pct(0.99),
        max_len=max_l,
        max_to_mean=max_l / mean if mean > 0 else 1.0,
        token_bubble_pct=bubble,
    )


def decode_step_time_s(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    active_batch: int,
    total_kv_tokens: int,
    tp: int = 4,
    dtype_bytes: float = 2.0,
) -> float:
    """Roofline decode latency for one token step across `active_batch` sequences.

    Each step reads active weights/tp + total KV cache/tp from HBM and executes
    2 * active_params * active_batch / tp FLOPs, plus small TP AllReduce overhead.
    """
    if active_batch <= 0:
        return 0.0
    weight_bytes_per_gpu = model.active_params_b * 1e9 * dtype_bytes / tp
    kv_bytes_per_gpu = total_kv_tokens * model.kv_bytes_per_token(dtype_bytes) / tp
    hbm_bw = gpu.hbm_bw_tb_s * 1e12 * HBM_DECODE_EFF
    t_mem = (weight_bytes_per_gpu + kv_bytes_per_gpu) / hbm_bw

    flops_per_gpu = 2.0 * model.active_params_b * 1e9 * active_batch / tp
    peak_flops = gpu.bf16_tflops * 1e12 * COMPUTE_DECODE_EFF
    t_comp = flops_per_gpu / peak_flops

    # 2 AllReduces per layer across TP ranks (small activation message).
    t_tp = 0.0
    if tp > 1:
        msg_bytes = active_batch * model.hidden_size * dtype_bytes
        nv_bw = gpu.nvlink_bw_gb_s * 1e9 * 0.75
        t_tp = 2.0 * model.layers * (2.5e-6 + 2.0 * (tp - 1) / tp * msg_bytes / nv_bw)

    return max(t_mem, t_comp) + t_tp


def simulate_sync_drain(
    lengths: list[int],
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    tp: int = 4,
    prompt_len: int = 1024,
    max_concurrency: int = 128,
    step_stride: int = 128,
) -> tuple[float, list[dict[str, float]]]:
    """Simulate a single replica draining `lengths` to completion with a sync barrier.

    Uses chunked time integration (stride tokens per tick) for speed while accurately
    tracking active concurrency, KV cache growth, and decode throughput collapse.
    """
    # Active queue runs up to max_concurrency sequences concurrently; as sequences
    # finish, waiting sequences from the same batch enter until queue is empty.
    waiting = list(lengths)
    # Each active entry: [remaining_tokens, generated_so_far]
    active: list[list[int]] = []
    while waiting and len(active) < max_concurrency:
        active.append([waiting.pop(0), 0])

    # Prefill cost for the batch (compute-bound, ~0.55 MFU).
    total_prompt_tokens = len(lengths) * prompt_len
    prefill_flops = total_prompt_tokens * model.prefill_flops_per_token() / tp
    t_prefill = prefill_flops / (gpu.bf16_tflops * 1e12 * COMPUTE_DECODE_EFF)

    elapsed = t_prefill
    trace: list[dict[str, float]] = []
    total_seqs = len(lengths)
    done_seqs = 0

    while active:
        b = len(active)
        total_kv = sum(prompt_len + gen for _, gen in active)
        dt_per_tok = decode_step_time_s(
            model, gpu, active_batch=b, total_kv_tokens=total_kv, tp=tp
        )
        # Advance by min(step_stride, min remaining) tokens.
        min_rem = min(rem for rem, _ in active)
        adv = min(step_stride, min_rem)
        dt = dt_per_tok * adv
        elapsed += dt

        next_active: list[list[int]] = []
        for rem, gen in active:
            new_rem = rem - adv
            new_gen = gen + adv
            if new_rem <= 0:
                done_seqs += 1
            else:
                next_active.append([new_rem, new_gen])
        while waiting and len(next_active) < max_concurrency:
            next_active.append([waiting.pop(0), 0])
        active = next_active

        tok_per_s_gpu = (b / dt_per_tok) / tp if dt_per_tok > 0 else 0.0
        trace.append(
            {
                "time_s": elapsed,
                "active_batch": float(b),
                "done_pct": 100.0 * done_seqs / total_seqs,
                "tok_per_s_gpu": tok_per_s_gpu,
            }
        )
    return elapsed, trace


def simulate_strategies(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    num_prompts: int = 64,
    group_size: int = 8,
    tp: int = 4,
    prompt_len: int = 1024,
    max_concurrency: int = 128,
    seed: int = 42,
) -> list[RolloutStrategyResult]:
    """Compare 4 rollout tail-mitigation strategies on identical heavy-tail workload."""
    n_target = num_prompts * group_size
    base_lengths = sample_heavy_tail_lengths(n_target, max_len=32768, seed=seed)
    long_threshold = 8192
    long_total = sum(1 for x in base_lengths if x >= long_threshold)

    # Ideal full-concurrency decode rate reference (no tail drain).
    mean_len = sum(base_lengths) / len(base_lengths)
    ref_dt = decode_step_time_s(
        model, gpu, active_batch=max_concurrency,
        total_kv_tokens=int(max_concurrency * (prompt_len + mean_len * 0.5)),
        tp=tp,
    )
    peak_tok_s_gpu = (max_concurrency / ref_dt) / tp

    results: list[RolloutStrategyResult] = []

    # 1. Sync barrier (baseline)
    t_sync, _ = simulate_sync_drain(
        base_lengths, model, gpu, tp=tp, prompt_len=prompt_len, max_concurrency=max_concurrency
    )
    tok_sync = sum(base_lengths)
    eff_sync = tok_sync / (t_sync * tp)
    results.append(
        RolloutStrategyResult(
            strategy="sync_barrier",
            wall_time_s=t_sync,
            completed_tokens=tok_sync,
            wasted_tokens=0,
            eff_tok_per_s_gpu=eff_sync,
            bubble_pct=max(0.0, 100.0 * (1.0 - eff_sync / peak_tok_s_gpu)),
            long_survival_pct=100.0,
        )
    )

    # 2. Hard truncation at 8192 tokens
    trunc_lengths = [min(x, 8192) for x in base_lengths]
    t_trunc, _ = simulate_sync_drain(
        trunc_lengths, model, gpu, tp=tp, prompt_len=prompt_len, max_concurrency=max_concurrency
    )
    tok_trunc = sum(trunc_lengths)
    eff_trunc = tok_trunc / (t_trunc * tp)
    # Any sequence originally > 8192 is truncated before finishing its reasoning chain.
    survived_trunc = sum(1 for x in base_lengths if long_threshold <= x <= 8192)
    results.append(
        RolloutStrategyResult(
            strategy="hard_trunc_8k",
            wall_time_s=t_trunc,
            completed_tokens=tok_trunc,
            wasted_tokens=sum(min(x, 8192) for x in base_lengths if x > 8192),
            eff_tok_per_s_gpu=eff_trunc,
            bubble_pct=max(0.0, 100.0 * (1.0 - eff_trunc / peak_tok_s_gpu)),
            long_survival_pct=100.0 * survived_trunc / max(1, long_total),
        )
    )

    # 3. Oversample 1.35x and abort slowest 35% once target n_target finish
    n_over = round(n_target * 1.35)
    over_lengths = sample_heavy_tail_lengths(n_over, max_len=32768, seed=seed)
    sorted_over = sorted(over_lengths)
    cutoff_len = sorted_over[n_target - 1]
    kept = [x for x in over_lengths if x <= cutoff_len][:n_target]
    aborted = [cutoff_len for x in over_lengths if x > cutoff_len]
    effective_run = kept + aborted
    t_over, _ = simulate_sync_drain(
        effective_run, model, gpu, tp=tp, prompt_len=prompt_len, max_concurrency=max_concurrency
    )
    tok_kept = sum(kept)
    tok_wasted = sum(aborted)
    eff_over = tok_kept / (t_over * tp)
    survived_over = sum(1 for x in kept if x >= long_threshold)
    over_long_total = sum(1 for x in over_lengths[:n_target] if x >= long_threshold)
    results.append(
        RolloutStrategyResult(
            strategy="oversample_1.35x",
            wall_time_s=t_over,
            completed_tokens=tok_kept,
            wasted_tokens=tok_wasted,
            eff_tok_per_s_gpu=eff_over,
            bubble_pct=max(0.0, 100.0 * (1.0 - eff_over / peak_tok_s_gpu)),
            long_survival_pct=min(100.0, 100.0 * survived_over / max(1, over_long_total)),
        )
    )

    # 4. Partial Rollout (continuous batching across steps: cut at step token budget,
    # pause unfinished traces, resume them in next step with KV recompute prefill).
    # In steady state, every slot stays 94%+ full; paused traces pay one extra prefill
    # pass when resumed (cheap compared to decode).
    step_cap = 4096
    paused_traces = [x for x in base_lengths if x > step_cap]
    resumed_prefill_tokens = sum(min(x, step_cap) + prompt_len for x in paused_traces)
    t_recompute = (
        resumed_prefill_tokens * model.prefill_flops_per_token() / tp
    ) / (gpu.bf16_tflops * 1e12 * COMPUTE_DECODE_EFF)

    # Continuous batching refills freed slots immediately from next-step prompts,
    # maintaining ~92% of max_concurrency throughout the step.
    steady_batch = max(1, round(max_concurrency * 0.92))
    steady_dt = decode_step_time_s(
        model, gpu, active_batch=steady_batch,
        total_kv_tokens=int(steady_batch * (prompt_len + mean_len * 0.65)),
        tp=tp,
    )
    t_prefill_base = (
        n_target * prompt_len * model.prefill_flops_per_token() / tp
    ) / (gpu.bf16_tflops * 1e12 * COMPUTE_DECODE_EFF)
    t_decode_steady = (tok_sync / steady_batch) * steady_dt
    t_partial = t_prefill_base + t_decode_steady + t_recompute
    eff_partial = tok_sync / (t_partial * tp)
    results.append(
        RolloutStrategyResult(
            strategy="partial_rollout",
            wall_time_s=t_partial,
            completed_tokens=tok_sync,
            wasted_tokens=0,
            eff_tok_per_s_gpu=eff_partial,
            bubble_pct=max(0.0, 100.0 * (1.0 - eff_partial / peak_tok_s_gpu)),
            long_survival_pct=100.0,
        )
    )
    return results


def simulate_replica_imbalance(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    num_replicas: int = 16,
    seqs_per_replica: int = 64,
    tp: int = 4,
    group_size: int = 8,
    prompt_len: int = 1024,
    step_stride: int = 128,
    seed: int = 7,
) -> dict[str, float]:
    """Compare static shard assignment vs online FIFO dynamic pull queue across replicas.

    Models a realistic GRPO workload where each prompt generates `group_size` (default 8)
    trajectories sharing prompt difficulty (Lomax heavy-tail base length with +/-25% jitter).
    Static sharding pins contiguous prompt groups to fixed replicas; an online dynamic pull
    queue dispatches trajectories strictly in FIFO arrival order (no clairvoyant LPT sorting)
    whenever any replica frees a concurrency slot. For 1 replica, both schedules are identical
    (exact 1.00x baseline).
    """
    total_seqs = num_replicas * seqs_per_replica
    rng = random.Random(seed)
    lengths: list[int] = []
    while len(lengths) < total_seqs:
        u = max(1e-9, rng.random())
        base_len = 256.0 + 1600.0 * (u ** (-1.0 / 1.65) - 1.0)
        for _ in range(min(group_size, total_seqs - len(lengths))):
            jitter = rng.uniform(0.75, 1.25)
            lengths.append(min(32768, max(256, round(base_len * jitter))))

    conc = 8

    # Static assignment: contiguous prompt-group slices per replica; slowest replica sets barrier.
    static_times: list[float] = []
    for r in range(num_replicas):
        shard = lengths[r * seqs_per_replica : (r + 1) * seqs_per_replica]
        t_r, _ = simulate_sync_drain(
            shard,
            model,
            gpu,
            tp=tp,
            prompt_len=prompt_len,
            max_concurrency=conc,
            step_stride=step_stride,
        )
        static_times.append(t_r)
    static_max = max(static_times)
    static_mean = sum(static_times) / len(static_times)
    static_skew_pct = 100.0 * (1.0 - static_mean / static_max)

    # Online FIFO dynamic pull queue (zero clairvoyance):
    # All replicas pull strictly from the head of the shared arrival queue whenever a slot opens.
    t_prefill_one = (prompt_len * model.prefill_flops_per_token() / tp) / (
        gpu.bf16_tflops * 1e12 * COMPUTE_DECODE_EFF
    )
    waiting = list(lengths)
    active: list[list[list[int]]] = [[] for _ in range(num_replicas)]
    clocks = [0.0 for _ in range(num_replicas)]
    for _ in range(conc):
        for r in range(num_replicas):
            if waiting:
                active[r].append([waiting.pop(0), 0])
                clocks[r] += t_prefill_one

    while any(active):
        r = min((i for i in range(num_replicas) if active[i]), key=lambda i: clocks[i])
        b = len(active[r])
        total_kv = sum(prompt_len + gen for _, gen in active[r])
        dt_per_tok = decode_step_time_s(
            model, gpu, active_batch=b, total_kv_tokens=total_kv, tp=tp
        )
        min_rem = min(rem for rem, _ in active[r])
        adv = min(step_stride, min_rem)
        clocks[r] += dt_per_tok * adv

        next_active: list[list[int]] = []
        for rem, gen in active[r]:
            new_rem = rem - adv
            if new_rem > 0:
                next_active.append([new_rem, gen + adv])
        while waiting and len(next_active) < conc:
            next_active.append([waiting.pop(0), 0])
            clocks[r] += t_prefill_one
        active[r] = next_active

    dyn_max = max(clocks)
    dyn_mean = sum(clocks) / len(clocks)
    dyn_skew_pct = 100.0 * (1.0 - dyn_mean / dyn_max)

    return {
        "replicas": float(num_replicas),
        "static_mean_s": static_mean,
        "static_max_s": static_max,
        "static_skew_pct": static_skew_pct,
        "dynamic_mean_s": dyn_mean,
        "dynamic_max_s": dyn_max,
        "dynamic_skew_pct": dyn_skew_pct,
        "speedup": static_max / dyn_max if dyn_max > 0 else 1.0,
    }


def scenario_tail_stats() -> list[LengthStats]:
    """Scenario 1: Extreme-value amplification as batch size N grows."""
    print("\n=== Scenario 1: Extreme-Value Tail Amplification (Lomax alpha=1.65, cap=32k) ===")
    header = (
        f"{'Batch N':>8} {'Mean':>7} {'P50':>7} {'P95':>8} {'P99':>8} "
        f"{'Max':>8} {'Max/Mean':>9} {'SlotBubble':>11}"
    )
    print(header)
    print("-" * len(header))
    stats_list: list[LengthStats] = []
    for n in (64, 128, 256, 512, 1024, 2048):
        lens = sample_heavy_tail_lengths(n, max_len=32768, seed=42)
        st = summarize_lengths(lens)
        stats_list.append(st)
        print(
            f"{st.count:>8d} {st.mean:>7.0f} {st.p50:>7.0f} {st.p95:>8.0f} {st.p99:>8.0f} "
            f"{st.max_len:>8d} {st.max_to_mean:>8.2f}x {st.token_bubble_pct:>10.1f}%"
        )
    return stats_list


def scenario_drain_bubble() -> list[dict[str, float]]:
    """Scenario 2: Decode throughput collapse during synchronous drain (Qwen3.8-27B TP=4 on H100)."""
    model = MODELS["qwen3.8-27b"]
    gpu = GPUS["h100-80g"]
    lens = sample_heavy_tail_lengths(512, max_len=32768, seed=42)
    total_s, trace = simulate_sync_drain(lens, model, gpu, tp=4, max_concurrency=128)
    print(f"\n=== Scenario 2: Sync Drain Concurrency & Throughput Collapse (Qwen3.8-27B TP=4 H100, Total={total_s:.1f}s) ===")
    header = f"{'Time(s)':>8} {'Time%':>7} {'DoneSeq%':>9} {'ActiveBatch':>12} {'Tok/s/GPU':>11}"
    print(header)
    print("-" * len(header))
    checkpoints = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95, 1.00]
    sampled: list[dict[str, float]] = []
    for frac in checkpoints:
        target_t = total_s * frac
        point = min(trace, key=lambda p: abs(p["time_s"] - target_t))
        sampled.append(point)
        print(
            f"{point['time_s']:>8.1f} {100.0 * point['time_s'] / total_s:>6.1f}% "
            f"{point['done_pct']:>8.1f}% {int(point['active_batch']):>12d} "
            f"{point['tok_per_s_gpu']:>11.1f}"
        )
    return sampled


def scenario_strategies() -> list[RolloutStrategyResult]:
    """Scenario 3: Compare 4 tail-mitigation strategies on Qwen3.8-27B TP=4 H100."""
    model = MODELS["qwen3.8-27b"]
    gpu = GPUS["h100-80g"]
    res_list = simulate_strategies(model, gpu, num_prompts=64, group_size=8, tp=4, max_concurrency=128)
    print("\n=== Scenario 3: Tail-Mitigation Strategy Comparison (Qwen3.8-27B TP=4 H100, 512 Seqs) ===")
    header = (
        f"{'Strategy':<18} {'Wall(s)':>8} {'EffTok/s/GPU':>13} {'Bubble%':>9} "
        f"{'WastedTok':>11} {'Long>=8k Surv%':>15}"
    )
    print(header)
    print("-" * len(header))
    for r in res_list:
        print(
            f"{r.strategy:<18} {r.wall_time_s:>8.1f} {r.eff_tok_per_s_gpu:>13.1f} "
            f"{r.bubble_pct:>8.1f}% {r.wasted_tokens:>11d} {r.long_survival_pct:>14.1f}%"
        )
    return res_list


def scenario_replica_imbalance() -> list[dict[str, float]]:
    """Scenario 4: Static sharding vs dynamic pull queue across 1..16 replicas."""
    model = MODELS["qwen3.8-27b"]
    gpu = GPUS["h100-80g"]
    print("\n=== Scenario 4: Multi-Replica Straggler Imbalance (Static Shard vs Online FIFO Dynamic Pull Queue) ===")
    header = (
        f"{'Replicas':>8} {'StaticMean':>11} {'StaticMax':>10} {'StaticSkew':>11} "
        f"{'DynMax':>8} {'DynSkew':>9} {'Speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, float]] = []
    for rep in (1, 4, 8, 16):
        r = simulate_replica_imbalance(model, gpu, num_replicas=rep, seqs_per_replica=64, tp=4, seed=7)
        rows.append(r)
        print(
            f"{rep:>8d} {r['static_mean_s']:>10.1f}s {r['static_max_s']:>9.1f}s "
            f"{r['static_skew_pct']:>10.1f}% {r['dynamic_max_s']:>7.1f}s "
            f"{r['dynamic_skew_pct']:>8.1f}% {r['speedup']:>7.2f}x"
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-11 Long-Tail Rollout & Continuous Batching Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "tail_stats", "drain_bubble", "strategies", "replica_imbalance"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "tail_stats"):
        scenario_tail_stats()
    if args.scenario in ("all", "drain_bubble"):
        scenario_drain_bubble()
    if args.scenario in ("all", "strategies"):
        scenario_strategies()
    if args.scenario in ("all", "replica_imbalance"):
        scenario_replica_imbalance()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
