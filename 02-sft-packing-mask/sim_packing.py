#!/usr/bin/env python3
"""SFT sequence packing, padding waste, varlen attention, and loss-mask simulator.

Models real heavy-tailed instruction datasets across Static Max-Pad, Dynamic
Batch-Pad, Sorted Bucketing, Sequential Greedy Packing, FFD, and BFD; computes
2D mask HBM explosion vs FlashAttention cu_seqlens; and quantifies the token
gradient weight bias of naive gradient-accumulation loss averaging.

Examples:
    python3 sim_packing.py --scenario all
    python3 sim_packing.py --scenario padding --pack-len 8192 --batch-size 16
    python3 sim_packing.py --scenario packing
    python3 sim_packing.py --scenario attn_cost --model qwen3-8b
    python3 sim_packing.py --scenario loss_bias
"""

from __future__ import annotations

import argparse
import bisect
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.rl_specs import GIB, GPUS, MIB, MODELS, GpuSpec, ModelSpec


@dataclass(frozen=True)
class PaddingStats:
    """Efficiency and compute overhead statistics for a batching strategy."""

    strategy: str
    num_batches: int
    valid_tokens: int
    padded_tokens: int
    valid_ratio_pct: float
    waste_ratio_pct: float
    attn_flops_ratio: float
    rel_speedup: float


@dataclass(frozen=True)
class PackingStats:
    """Bin-packing efficiency metrics for a sequence packing algorithm."""

    algorithm: str
    pack_len: int
    num_samples: int
    num_bins: int
    valid_tokens: int
    capacity_tokens: int
    fill_rate_pct: float
    tail_waste_tokens: int
    speedup_vs_static: float


@dataclass(frozen=True)
class AttnCostRow:
    """Memory and compute comparison across attention masking implementations."""

    mode: str
    pack_len: int
    num_subseqs: int
    mask_mib: float
    attn_gflops: float
    mlp_gflops: float
    total_gflops: float
    step_ms_h100: float


@dataclass(frozen=True)
class MicroBatchBias:
    """Loss and per-token gradient weight comparison across micro-batches."""

    mb_index: int
    valid_tokens: int
    avg_token_loss: float
    naive_weight_per_tok: float
    global_weight_per_tok: float
    weight_ratio: float


def generate_sft_lengths(
    n_samples: int = 4000,
    max_len: int = 8192,
    seed: int = 42,
) -> list[int]:
    """Generate a deterministic heavy-tailed SFT corpus (QA + code + long-doc).

    Mixture: 65% short/medium chat (median ~480), 25% multi-turn/code (~1400),
    10% long-context reasoning/doc (~3600), clipped to [64, max_len].
    """
    rng = random.Random(seed)
    lengths: list[int] = []
    for _ in range(n_samples):
        u = rng.random()
        if u < 0.65:
            val = rng.lognormvariate(math.log(480.0), 0.55)
        elif u < 0.90:
            val = rng.lognormvariate(math.log(1400.0), 0.50)
        else:
            val = rng.lognormvariate(math.log(3600.0), 0.45)
        clamped = max(64, min(max_len, round(val)))
        lengths.append(clamped)
    return lengths


def summarize_distribution(lengths: list[int]) -> dict[str, float]:
    s = sorted(lengths)
    n = len(s)
    return {
        "count": float(n),
        "mean": sum(s) / n,
        "p50": float(s[int(0.50 * (n - 1))]),
        "p90": float(s[int(0.90 * (n - 1))]),
        "p99": float(s[int(0.99 * (n - 1))]),
        "max": float(s[-1]),
    }


def eval_padding_strategies(
    lengths: list[int],
    max_len: int = 8192,
    batch_size: int = 16,
) -> list[PaddingStats]:
    """Compare Static Max-Pad, Dynamic Batch-Pad, Length-Sorted Bucketing, and BFD Packing."""
    valid_tokens = sum(lengths)
    ideal_attn_sq = sum(x * x for x in lengths)
    n = len(lengths)

    # 1. Static Max-Pad: every sample padded to max_len.
    num_batches = math.ceil(n / batch_size)
    static_padded = n * max_len
    static_attn_sq = n * (max_len * max_len)

    # 2. Dynamic Batch-Pad: shuffle order, each batch pads to batch max.
    dyn_padded = 0
    dyn_attn_sq = 0
    for i in range(0, n, batch_size):
        chunk = lengths[i : i + batch_size]
        bmax = max(chunk)
        dyn_padded += len(chunk) * bmax
        dyn_attn_sq += len(chunk) * (bmax * bmax)

    # 3. Sorted Length Bucketing: sort by length, then batch dynamically.
    sorted_lens = sorted(lengths)
    sort_padded = 0
    sort_attn_sq = 0
    for i in range(0, n, batch_size):
        chunk = sorted_lens[i : i + batch_size]
        bmax = max(chunk)
        sort_padded += len(chunk) * bmax
        sort_attn_sq += len(chunk) * (bmax * bmax)

    # 4. BFD Packing + FlashAttention varlen (no cross-sample attention bloat).
    bfd_bins = pack_bfd(lengths, max_len)
    pack_padded = len(bfd_bins) * max_len
    pack_batches = math.ceil(len(bfd_bins) / batch_size)
    # Varlen attention computes exact per-subsequence quadratic sum.
    pack_attn_sq = ideal_attn_sq

    def _build(
        name: str, batches: int, padded: int, attn_sq: int
    ) -> PaddingStats:
        valid_pct = 100.0 * valid_tokens / padded
        # Linear compute dominates at medium L, so effective step cost scales with padded tokens.
        speedup = static_padded / padded
        return PaddingStats(
            strategy=name,
            num_batches=batches,
            valid_tokens=valid_tokens,
            padded_tokens=padded,
            valid_ratio_pct=valid_pct,
            waste_ratio_pct=100.0 - valid_pct,
            attn_flops_ratio=attn_sq / ideal_attn_sq,
            rel_speedup=speedup,
        )

    return [
        _build("Static Max-Pad", num_batches, static_padded, static_attn_sq),
        _build("Dynamic Batch-Pad", num_batches, dyn_padded, dyn_attn_sq),
        _build("Sorted Bucketing", num_batches, sort_padded, sort_attn_sq),
        _build("BFD Pack + Varlen", pack_batches, pack_padded, pack_attn_sq),
    ]


def pack_sequential_greedy(lengths: list[int], pack_len: int) -> list[list[int]]:
    """Append samples in stream order; open a new bin when next sample overflows."""
    bins: list[list[int]] = []
    cur: list[int] = []
    cur_len = 0
    for length in lengths:
        if length > pack_len:
            raise ValueError(f"sample length {length} exceeds pack_len {pack_len}")
        if cur_len + length <= pack_len:
            cur.append(length)
            cur_len += length
        else:
            if cur:
                bins.append(cur)
            cur = [length]
            cur_len = length
    if cur:
        bins.append(cur)
    return bins


def pack_ffd(lengths: list[int], pack_len: int) -> list[list[int]]:
    """First-Fit Decreasing: sort descending and place into earliest fitting bin."""
    bins: list[list[int]] = []
    rem: list[int] = []
    for length in sorted(lengths, reverse=True):
        if length > pack_len:
            raise ValueError(f"sample length {length} exceeds pack_len {pack_len}")
        placed = False
        for idx, space in enumerate(rem):
            if space >= length:
                bins[idx].append(length)
                rem[idx] -= length
                placed = True
                break
        if not placed:
            bins.append([length])
            rem.append(pack_len - length)
    return bins


def pack_bfd(lengths: list[int], pack_len: int) -> list[list[int]]:
    """Best-Fit Decreasing: sort descending and place into tightest fitting bin.

    Uses a sorted remaining-capacity index for O(N log B) execution.
    """
    bins: list[list[int]] = []
    # Maintain parallel sorted list of (remaining_space, bin_index).
    free_list: list[tuple[int, int]] = []
    for length in sorted(lengths, reverse=True):
        if length > pack_len:
            raise ValueError(f"sample length {length} exceeds pack_len {pack_len}")
        pos = bisect.bisect_left(free_list, (length, -1))
        if pos < len(free_list):
            space, b_idx = free_list.pop(pos)
            bins[b_idx].append(length)
            new_space = space - length
            bisect.insort(free_list, (new_space, b_idx))
        else:
            b_idx = len(bins)
            bins.append([length])
            bisect.insort(free_list, (pack_len - length, b_idx))
    return bins


def evaluate_packing(
    lengths: list[int],
    pack_len: int,
    algo_name: str,
    bins: list[list[int]],
) -> PackingStats:
    valid_tokens = sum(lengths)
    cap = len(bins) * pack_len
    fill_pct = 100.0 * valid_tokens / cap
    static_cap = len(lengths) * pack_len
    return PackingStats(
        algorithm=algo_name,
        pack_len=pack_len,
        num_samples=len(lengths),
        num_bins=len(bins),
        valid_tokens=valid_tokens,
        capacity_tokens=cap,
        fill_rate_pct=fill_pct,
        tail_waste_tokens=cap - valid_tokens,
        speedup_vs_static=static_cap / cap,
    )


def build_cu_seqlens(subseq_lengths: list[int]) -> tuple[list[int], list[int]]:
    """Build FlashAttention cu_seqlens and reset position_ids for one packed row."""
    cu_seqlens = [0]
    pos_ids: list[int] = []
    acc = 0
    for length in subseq_lengths:
        acc += length
        cu_seqlens.append(acc)
        pos_ids.extend(range(length))
    return cu_seqlens, pos_ids


def eval_attention_mask_costs(
    model: ModelSpec,
    gpu: GpuSpec,
    pack_len: int = 8192,
    subseq_len: int = 1024,
    micro_batch: int = 2,
    train_mfu: float = 0.42,
    checkpointing: bool = True,
) -> list[AttnCostRow]:
    """Compare 2D dense causal mask, 2D block-diagonal mask, and FlashAttention varlen.

    Causal attention FLOPs per layer: forward = 2 * H_q * d * T^2, backward = 4 * H_q * d * T^2.
    Without activation checkpointing (3x forward): 6 * L * H_q * d * sum(T_i^2).
    With full activation checkpointing (4x forward, matching 8 * N_active linear FLOPs):
    8 * L * H_q * d * sum(T_i^2) (2 fwd + 2 recompute fwd + 4 bwd).
    """
    num_subseqs = pack_len // subseq_len
    # Dense linear training FLOPs: 8 * N_active (4x fwd) with checkpointing, else 6 * N_active (3x fwd).
    mlp_flops = micro_batch * pack_len * model.training_flops_per_token(checkpointing=checkpointing)

    # Causal attention FLOPs across all layers, using the same checkpointing multiplier as linear layers.
    attn_mult = 8.0 if checkpointing else 6.0
    attn_coeff = attn_mult * model.layers * model.num_q_heads * model.head_dim
    full_causal_attn_flops = micro_batch * attn_coeff * (pack_len * pack_len)
    varlen_causal_attn_flops = (
        micro_batch * attn_coeff * (num_subseqs * subseq_len * subseq_len)
    )

    # 2D float mask [B, 1, pack_len, pack_len] in BF16 (2 B/elem).
    mask_2d_mib = (micro_batch * pack_len * pack_len * 2.0) / MIB
    # cu_seqlens (int32) + position_ids (int32): negligible metadata.
    varlen_meta_mib = ((micro_batch * (num_subseqs + 1) + micro_batch * pack_len) * 4.0) / MIB

    eff_flops_s = gpu.bf16_tflops * 1e12 * train_mfu

    def _row(mode: str, mask_mib: float, attn_flops: float) -> AttnCostRow:
        total_flops = mlp_flops + attn_flops
        step_ms = (total_flops / eff_flops_s) * 1e3
        return AttnCostRow(
            mode=mode,
            pack_len=pack_len,
            num_subseqs=num_subseqs,
            mask_mib=mask_mib,
            attn_gflops=attn_flops / 1e9,
            mlp_gflops=mlp_flops / 1e9,
            total_gflops=total_flops / 1e9,
            step_ms_h100=step_ms,
        )

    return [
        _row("Naive 2D Causal (Leaky)", mask_2d_mib, full_causal_attn_flops),
        _row("2D Block-Diag (SDPA)", mask_2d_mib, full_causal_attn_flops),
        _row("FlashAttn Varlen", varlen_meta_mib, varlen_causal_attn_flops),
    ]


def eval_loss_accumulation_bias(
    micro_batches: list[tuple[int, float]] | None = None,
) -> tuple[list[MicroBatchBias], float, float]:
    """Compare naive mean-of-microbatch-means vs exact global token-normalized loss.

    Each tuple is (valid_supervised_tokens, mean_cross_entropy_loss_in_microbatch).
    """
    if micro_batches is None:
        # Realistic gradient-accumulation step (GA=4):
        # MB0 has concise QA replies (128 supervised tokens), MB3 has long CoT (2048 tokens).
        micro_batches = [
            (128, 2.40),
            (512, 1.85),
            (1024, 1.50),
            (2048, 1.15),
        ]
    ga = len(micro_batches)
    total_valid = sum(t for t, _ in micro_batches)
    naive_loss = sum(loss for _, loss in micro_batches) / ga
    global_loss = sum(t * loss for t, loss in micro_batches) / total_valid

    rows: list[MicroBatchBias] = []
    for idx, (tokens, loss) in enumerate(micro_batches):
        naive_w = 1.0 / (ga * tokens)
        global_w = 1.0 / total_valid
        rows.append(
            MicroBatchBias(
                mb_index=idx,
                valid_tokens=tokens,
                avg_token_loss=loss,
                naive_weight_per_tok=naive_w,
                global_weight_per_tok=global_w,
                weight_ratio=naive_w / global_w,
            )
        )
    return rows, naive_loss, global_loss


def mask_2d_gib(micro_batch: int, pack_len: int, dtype_bytes: int = 2) -> float:
    return (micro_batch * pack_len * pack_len * dtype_bytes) / GIB


def run_padding_scenario(pack_len: int, batch_size: int) -> None:
    lengths = generate_sft_lengths(n_samples=4000, max_len=pack_len, seed=42)
    dist = summarize_distribution(lengths)
    print(
        f"=== Scenario 1: Padding Waste on Heavy-Tailed SFT Corpus "
        f"(N={int(dist['count'])}, max_len={pack_len}, BS={batch_size}) ==="
    )
    print(
        f"Length distribution: mean={dist['mean']:.1f}, P50={dist['p50']:.0f}, "
        f"P90={dist['p90']:.0f}, P99={dist['p99']:.0f}, max={dist['max']:.0f}"
    )
    stats = eval_padding_strategies(lengths, max_len=pack_len, batch_size=batch_size)
    hdr = (
        f"{'Strategy':<20} {'Batches':>8} {'Valid%':>8} {'Waste%':>8} "
        f"{'AttnX':>8} {'Speedup':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for st in stats:
        print(
            f"{st.strategy:<20} {st.num_batches:>8d} {st.valid_ratio_pct:>7.2f}% "
            f"{st.waste_ratio_pct:>7.2f}% {st.attn_flops_ratio:>7.2f}x "
            f"{st.rel_speedup:>7.2f}x"
        )
    print()


def run_packing_scenario() -> None:
    print("=== Scenario 2: Packing Algorithms Across Window Sizes (N=4000, seed=42) ===")
    hdr = (
        f"{'Window':>7} {'Algorithm':<18} {'Bins':>6} {'Fill%':>8} "
        f"{'WasteTok':>10} {'vs Static':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for win in (4096, 8192, 16384):
        lens = generate_sft_lengths(n_samples=4000, max_len=win, seed=42)
        for name, fn in (
            ("Seq Greedy", pack_sequential_greedy),
            ("FFD", pack_ffd),
            ("BFD", pack_bfd),
        ):
            st = evaluate_packing(lens, win, name, fn(lens, win))
            print(
                f"{win:>7d} {st.algorithm:<18} {st.num_bins:>6d} "
                f"{st.fill_rate_pct:>7.2f}% {st.tail_waste_tokens:>10d} "
                f"{st.speedup_vs_static:>9.2f}x"
            )
    print()


def run_attn_cost_scenario(model_key: str, gpu_key: str) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 3: Mask Memory & Attention FLOPs ({model.name} on {gpu.name}, "
        f"B=2, subseq=1024) ==="
    )
    hdr = (
        f"{'PackLen':>7} {'Mode':<24} {'Mask(MiB)':>10} {'Attn(GF)':>10} "
        f"{'MLP(GF)':>10} {'Total(GF)':>10} {'Step(ms)':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for plen in (4096, 8192, 16384, 32768):
        rows = eval_attention_mask_costs(model, gpu, pack_len=plen, subseq_len=1024, micro_batch=2)
        for r in rows:
            print(
                f"{r.pack_len:>7d} {r.mode:<24} {r.mask_mib:>10.2f} "
                f"{r.attn_gflops:>10.1f} {r.mlp_gflops:>10.1f} "
                f"{r.total_gflops:>10.1f} {r.step_ms_h100:>9.2f}"
            )
    print()


def run_loss_bias_scenario() -> None:
    rows, naive_loss, global_loss = eval_loss_accumulation_bias()
    print("=== Scenario 4: Gradient Accumulation Loss Normalization Bias (GA=4) ===")
    hdr = (
        f"{'MB':>3} {'ValidTok':>9} {'MeanCE':>8} {'NaiveW/tok':>12} "
        f"{'GlobalW/tok':>12} {'BiasRatio':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.mb_index:>3d} {r.valid_tokens:>9d} {r.avg_token_loss:>8.2f} "
            f"{r.naive_weight_per_tok:>12.6f} {r.global_weight_per_tok:>12.6f} "
            f"{r.weight_ratio:>9.2f}x"
        )
    rel_err = 100.0 * (naive_loss - global_loss) / global_loss
    print(
        f"Reported step loss: naive={naive_loss:.4f} vs exact_global={global_loss:.4f} "
        f"(overestimate {rel_err:+.2f}%)\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT packing and loss-mask simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "padding", "packing", "attn_cost", "loss_bias"),
        default="all",
    )
    parser.add_argument("--pack-len", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", choices=tuple(MODELS.keys()), default="qwen3-8b")
    parser.add_argument("--gpu", choices=tuple(GPUS.keys()), default="h100-80g")
    args = parser.parse_args()

    if args.scenario in ("all", "padding"):
        run_padding_scenario(args.pack_len, args.batch_size)
    if args.scenario in ("all", "packing"):
        run_packing_scenario()
    if args.scenario in ("all", "attn_cost"):
        run_attn_cost_scenario(args.model, args.gpu)
    if args.scenario in ("all", "loss_bias"):
        run_loss_bias_scenario()


if __name__ == "__main__":
    main()
