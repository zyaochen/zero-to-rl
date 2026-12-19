#!/usr/bin/env python3
"""LoRA and QLoRA memory, dequantization overhead, and checkpointing ledger simulator.

Computes exact trainable parameter counts across target modules and ranks,
NF4 vs NF4+Double-Quantization bit-widths, dequantization HBM traffic across
None/Selective/Full checkpointing, and single/multi-GPU fit matrices.

Examples:
    python3 sim_lora.py --scenario all
    python3 sim_lora.py --scenario rank_sweep --model llama3-70b
    python3 sim_lora.py --scenario qlora_overhead --model qwen3.8-27b --gpu h100-80g
    python3 sim_lora.py --scenario checkpoint --model qwen3.8-27b --gpu h100-80g
    python3 sim_lora.py --scenario fit_matrix
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.rl_specs import GIB, GPUS, MODELS, GpuSpec, ModelSpec

# Effective bytes per parameter for quantized base weights.
BF16_BYTES = 2.0
# NF4 blocksize=64 with FP32 absmax (4 + 32/64 = 4.50 bits = 0.5625 B).
NF4_BYTES = (4.0 + 32.0 / 64.0) / 8.0
# NF4 + Double Quantization (blocksize=64 FP8 absmax + 256-block FP32 scale):
# 4 + 8/64 + 32/(64*256) = 4.126953125 bits = 0.515869140625 B.
NF4_DQ_BYTES = (4.0 + 8.0 / 64.0 + 32.0 / (64.0 * 256.0)) / 8.0

DEFAULT_TRAIN_MFU = 0.42
DEFAULT_DEQUANT_BW_EFF = 0.65
FRAMEWORK_OVERHEAD_GIB = 3.0


@dataclass(frozen=True)
class LoraRankRow:
    """LoRA trainable parameter and static memory ledger for one rank/target setup."""

    model_name: str
    target_set: str
    rank: int
    lora_params_m: float
    trainable_pct: float
    full_ft_static_gib: float
    bf16_lora_static_gib: float
    qlora_dq_static_gib: float
    static_ratio_vs_full: float


@dataclass(frozen=True)
class StepTimingRow:
    """Per-step memory and wall-clock breakdown across Full-FT, LoRA, and QLoRA."""

    mode: str
    checkpoint: str
    dequant_passes: int
    base_weight_gib: float
    lora_state_gib: float
    act_and_logit_gib: float
    total_mem_gib: float
    base_gemm_ms: float
    lora_branch_ms: float
    dequant_ms: float
    total_step_ms: float
    rel_speed_vs_bf16_lora: float


@dataclass(frozen=True)
class FitEntry:
    """Single-GPU hardware fit and cost per million tokens."""

    gpu_name: str
    model_name: str
    mode: str
    total_mem_gib: float
    hbm_gib: float
    fits: bool
    step_ms: float
    usd_per_m_tok: float


def lora_trainable_params(
    model: ModelSpec,
    rank: int,
    target_set: str = "all_linear",
) -> int:
    """Exact trainable LoRA parameters across all layers for the given target set.

    Each Linear(d_in, d_out) attaches A(r, d_in) + B(d_out, r) = r * (d_in + d_out).
    Projection sets:
    - attn_qv:    2 projections (q_proj, v_proj)
    - attn_qkv_o: 4 projections (q_proj, k_proj, v_proj, o_proj)
    - all_linear: all 7 linear projections per layer (q_proj, k_proj, v_proj, o_proj,
                  gate_proj, up_proj, down_proj; MLP repeated across num_experts for MoE).
                  For Llama-3-70B at r=64: 80 * 64 * (2*(8192+8192) + 2*(8192+1024)
                  + 3*(8192+28672)) = 828,375,040 (828.38M).
    """
    if rank <= 0:
        raise ValueError("rank must be > 0")
    h = model.hidden_size
    q_dim = model.num_q_heads * model.head_dim
    kv_dim = model.num_kv_heads * model.head_dim
    inter = model.intermediate_size

    q_p = rank * (h + q_dim)
    k_p = rank * (h + kv_dim)
    v_p = rank * (h + kv_dim)
    o_p = rank * (q_dim + h)
    # SwiGLU: gate (h -> inter), up (h -> inter), down (inter -> h).
    mlp_unit = 3 * rank * (h + inter)

    if target_set == "attn_qv":
        per_layer = q_p + v_p
    elif target_set == "attn_qkv_o":
        per_layer = q_p + k_p + v_p + o_p
    elif target_set == "all_linear":
        experts = model.num_experts if model.is_moe else 1
        per_layer = (q_p + k_p + v_p + o_p) + experts * mlp_unit
    else:
        raise ValueError(f"unknown target_set: {target_set}")
    return per_layer * model.layers


def eval_rank_row(
    model: ModelSpec,
    rank: int,
    target_set: str = "all_linear",
) -> LoraRankRow:
    """Compute static memory breakdown for Full-FT, BF16 LoRA, and QLoRA (NF4+DQ)."""
    total_params = model.params_b * 1e9
    lora_p = lora_trainable_params(model, rank, target_set)
    lora_state_gib = lora_p * 16.0 / GIB

    full_ft_static = total_params * 16.0 / GIB
    bf16_lora_static = total_params * BF16_BYTES / GIB + lora_state_gib
    qlora_dq_static = total_params * NF4_DQ_BYTES / GIB + lora_state_gib
    return LoraRankRow(
        model_name=model.name,
        target_set=target_set,
        rank=rank,
        lora_params_m=lora_p / 1e6,
        trainable_pct=100.0 * lora_p / total_params,
        full_ft_static_gib=full_ft_static,
        bf16_lora_static_gib=bf16_lora_static,
        qlora_dq_static_gib=qlora_dq_static,
        static_ratio_vs_full=full_ft_static / qlora_dq_static,
    )


def estimate_activation_and_logits_gib(
    model: ModelSpec,
    micro_batch: int,
    seq_len: int,
    checkpoint: str = "full",
    chunked_logits: bool = True,
) -> float:
    """Estimate activation + chunked logits memory in GiB for none/selective/full ckpt."""
    bth = micro_batch * seq_len * model.hidden_size
    if checkpoint == "none":
        act_bytes = 34.0 * bth * model.layers
    elif checkpoint == "selective":
        # Recompute attention softmax/dropout/norm (~55% of act) while keeping linear inputs.
        act_bytes = 14.0 * bth * model.layers
    elif checkpoint == "full":
        act_bytes = 2.0 * bth * model.layers + 34.0 * bth
    else:
        raise ValueError(f"unsupported checkpoint mode: {checkpoint}")

    logit_seq = max(256, seq_len // 8) if chunked_logits else seq_len
    logits_bytes = micro_batch * logit_seq * model.vocab_size * 8.0
    return (act_bytes + logits_bytes) / GIB


def simulate_training_step(
    model: ModelSpec,
    gpu: GpuSpec,
    mode: str,
    checkpoint: str = "full",
    rank: int = 32,
    target_set: str = "all_linear",
    micro_batch: int = 2,
    seq_len: int = 4096,
    grad_accum: int = 4,
    chunked_logits: bool = True,
    fused_dequant: bool = True,
) -> StepTimingRow:
    """Model per-step HBM footprint and wall-clock time for Full-FT, BF16 LoRA, and QLoRA.

    Key physics:
    - Full-FT: base FLOPs = 6*N (none), 6.6*N (selective), 8*N (full ckpt).
    - LoRA/QLoRA: frozen base skips dW GEMM -> 4*N (none), 4.5*N (selective), 6*N (full).
    - QLoRA NF4 dequantization runs 2 times per micro-batch (fwd + bwd dX) under
      none/selective checkpointing, and 3 times under full checkpointing (recompute fwd).
    - With fused on-the-fly register/SRAM dequantization (default, fused_dequant=True),
      only the compressed NF4 weights plus blockwise scales (base_bytes ~0.52-0.56 B/param)
      are read from HBM, avoiding double-counting BF16 weight HBM reads. Legacy unfused
      materialization (fused_dequant=False) adds 2.0 B/param BF16 temp write to HBM.
    """
    total_params = model.params_b * 1e9
    active_params = model.active_params_b * 1e9
    tokens_per_mb = micro_batch * seq_len
    total_tokens = tokens_per_mb * grad_accum

    lora_p = 0 if mode == "full_ft" else lora_trainable_params(model, rank, target_set)
    eff_flops_s = gpu.bf16_tflops * 1e12 * DEFAULT_TRAIN_MFU
    eff_bw_b_s = gpu.hbm_bw_tb_s * 1e12 * DEFAULT_DEQUANT_BW_EFF

    if mode == "full_ft":
        base_bytes = 0.0
        base_weight_gib = 0.0
        lora_state_gib = total_params * 16.0 / GIB
        flop_coeff = {"none": 6.0, "selective": 6.6, "full": 8.0}[checkpoint]
        dequant_passes = 0
    elif mode == "bf16_lora":
        base_bytes = BF16_BYTES
        base_weight_gib = total_params * BF16_BYTES / GIB
        lora_state_gib = lora_p * 16.0 / GIB
        flop_coeff = {"none": 4.0, "selective": 4.5, "full": 6.0}[checkpoint]
        dequant_passes = 0
    elif mode in ("qlora_nf4", "qlora_dq"):
        base_bytes = NF4_BYTES if mode == "qlora_nf4" else NF4_DQ_BYTES
        base_weight_gib = total_params * base_bytes / GIB
        lora_state_gib = lora_p * 16.0 / GIB
        flop_coeff = {"none": 4.0, "selective": 4.5, "full": 6.0}[checkpoint]
        # Selective checkpointing keeps linear layer checkpoints so base weights
        # do not need a third dequantization pass; full checkpointing does 3 passes.
        dequant_passes = 3 if checkpoint == "full" else 2
    else:
        raise ValueError(f"unsupported mode: {mode}")

    act_logit_gib = estimate_activation_and_logits_gib(
        model,
        micro_batch,
        seq_len,
        checkpoint=checkpoint,
        chunked_logits=chunked_logits,
    )
    total_mem_gib = (
        base_weight_gib + lora_state_gib + act_logit_gib + FRAMEWORK_OVERHEAD_GIB
    )

    # 1. Base model GEMM time across grad_accum micro-batches.
    base_gemm_flops = total_tokens * flop_coeff * active_params
    base_gemm_ms = (base_gemm_flops / eff_flops_s) * 1e3

    # 2. LoRA low-rank branch (A, B fwd + bwd + small-matrix launch overhead).
    if mode == "full_ft":
        lora_branch_ms = 0.0
    else:
        # Active LoRA params scale by top_k/num_experts for MoE.
        active_ratio = (
            model.top_k / model.num_experts if (model.is_moe and target_set == "all_linear") else 1.0
        )
        lora_flops = total_tokens * 6.0 * (lora_p * active_ratio)
        # Small low-rank kernels run at ~35% of dense MFU due to lower arithmetic intensity.
        lora_branch_ms = (lora_flops / (eff_flops_s * 0.35)) * 1e3

    # 3. NF4 blockwise dequantization incremental HBM traffic.
    if dequant_passes > 0:
        # On-the-fly register/SRAM dequantization reads only compressed NF4 + scale bytes
        # (base_bytes = 0.5625 B or 0.5159 B/param) from HBM, avoiding double-counting full
        # BF16 HBM weight reads already accounted for in base_gemm_ms. Legacy unfused kernels
        # additionally materialize a 2.0 B/param BF16 temp buffer to HBM. LUT/unpack adds ~1.35x.
        extra_hbm_bytes = 0.0 if fused_dequant else 2.0
        bytes_per_pass = active_params * (base_bytes + extra_hbm_bytes) * 1.35
        dequant_ms = (grad_accum * dequant_passes * bytes_per_pass / eff_bw_b_s) * 1e3
    else:
        dequant_ms = 0.0

    total_ms = base_gemm_ms + lora_branch_ms + dequant_ms
    return StepTimingRow(
        mode=mode,
        checkpoint=checkpoint,
        dequant_passes=dequant_passes,
        base_weight_gib=base_weight_gib,
        lora_state_gib=lora_state_gib,
        act_and_logit_gib=act_logit_gib,
        total_mem_gib=total_mem_gib,
        base_gemm_ms=base_gemm_ms,
        lora_branch_ms=lora_branch_ms,
        dequant_ms=dequant_ms,
        total_step_ms=total_ms,
        rel_speed_vs_bf16_lora=1.0,
    )


def compare_qlora_overhead(
    model: ModelSpec,
    gpu: GpuSpec,
    rank: int = 32,
    micro_batch: int = 2,
    seq_len: int = 4096,
    grad_accum: int = 4,
) -> list[StepTimingRow]:
    """Compare Full-FT, BF16 LoRA, QLoRA NF4, and QLoRA NF4+DQ under full checkpointing."""
    raw = [
        simulate_training_step(
            model,
            gpu,
            m,
            checkpoint="full",
            rank=rank,
            micro_batch=micro_batch,
            seq_len=seq_len,
            grad_accum=grad_accum,
        )
        for m in ("full_ft", "bf16_lora", "qlora_nf4", "qlora_dq")
    ]
    ref_ms = raw[1].total_step_ms  # BF16 LoRA baseline
    return [
        StepTimingRow(
            mode=r.mode,
            checkpoint=r.checkpoint,
            dequant_passes=r.dequant_passes,
            base_weight_gib=r.base_weight_gib,
            lora_state_gib=r.lora_state_gib,
            act_and_logit_gib=r.act_and_logit_gib,
            total_mem_gib=r.total_mem_gib,
            base_gemm_ms=r.base_gemm_ms,
            lora_branch_ms=r.lora_branch_ms,
            dequant_ms=r.dequant_ms,
            total_step_ms=r.total_step_ms,
            rel_speed_vs_bf16_lora=ref_ms / r.total_step_ms,
        )
        for r in raw
    ]


def eval_single_gpu_fit_matrix(
    seq_len: int = 4096,
    micro_batch: int = 1,
    rank: int = 32,
) -> list[FitEntry]:
    """Evaluate single-GPU fit across 4 GPUs x 4 models x (BF16 LoRA, QLoRA DQ)."""
    entries: list[FitEntry] = []
    model_keys = ("qwen3-8b", "qwen3.8-27b", "qwen3.5-35b-a3b", "llama3-70b")
    gpu_keys = ("rtx-pro-6000", "h100-80g", "h200-141g", "b200-180g")
    tokens_per_step = micro_batch * seq_len * 4  # grad_accum=4

    for gk in gpu_keys:
        gpu = GPUS[gk]
        for mk in model_keys:
            model = MODELS[mk]
            # For MoE, default to attention-only LoRA to avoid 256-expert adapter bloat.
            target = "attn_qkv_o" if model.is_moe else "all_linear"
            for mode in ("bf16_lora", "qlora_dq"):
                st = simulate_training_step(
                    model,
                    gpu,
                    mode,
                    checkpoint="full",
                    rank=rank,
                    target_set=target,
                    micro_batch=micro_batch,
                    seq_len=seq_len,
                    grad_accum=4,
                )
                fits = st.total_mem_gib <= gpu.hbm_gib
                sec_per_m_tok = (st.total_step_ms / 1e3) * (1e6 / tokens_per_step)
                usd_per_m_tok = (sec_per_m_tok / 3600.0) * gpu.hourly_usd
                entries.append(
                    FitEntry(
                        gpu_name=gpu.name,
                        model_name=model.name,
                        mode=mode,
                        total_mem_gib=st.total_mem_gib,
                        hbm_gib=gpu.hbm_gib,
                        fits=fits,
                        step_ms=st.total_step_ms,
                        usd_per_m_tok=usd_per_m_tok,
                    )
                )
    return entries


def run_rank_sweep_scenario(model_key: str) -> None:
    model = MODELS[model_key]
    print(f"=== Scenario 1: LoRA Rank & Target Module Sweep ({model.name}) ===")
    hdr = (
        f"{'Target':<12} {'Rank':>5} {'LoRA(M)':>9} {'Train%':>8} "
        f"{'FullFT(G)':>10} {'BF16LoRA':>9} {'QLoRA-DQ':>9} {'Compress':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for target in ("attn_qv", "attn_qkv_o", "all_linear"):
        for r in (8, 16, 32, 64, 128, 256):
            row = eval_rank_row(model, r, target)
            print(
                f"{row.target_set:<12} {row.rank:>5d} {row.lora_params_m:>9.2f} "
                f"{row.trainable_pct:>7.3f}% {row.full_ft_static_gib:>10.2f} "
                f"{row.bf16_lora_static_gib:>9.2f} {row.qlora_dq_static_gib:>9.2f} "
                f"{row.static_ratio_vs_full:>8.1f}x"
            )

    # Also highlight MoE expert-LoRA bloat at r=64.
    moe = MODELS["qwen3.5-35b-a3b"]
    r_attn = eval_rank_row(moe, 64, "attn_qkv_o")
    r_all = eval_rank_row(moe, 64, "all_linear")
    print(
        f"\nMoE LoRA trap ({moe.name}, r=64): attn_qkv_o={r_attn.lora_params_m:.2f}M "
        f"({r_attn.trainable_pct:.3f}%, QLoRA static {r_attn.qlora_dq_static_gib:.2f} GiB) vs "
        f"all_linear(256 experts)={r_all.lora_params_m:.2f}M ({r_all.trainable_pct:.2f}%, "
        f"QLoRA static {r_all.qlora_dq_static_gib:.2f} GiB)\n"
    )


def run_qlora_overhead_scenario(model_key: str, gpu_key: str) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 2: Full-FT vs BF16 LoRA vs QLoRA Overhead "
        f"({model.name} on {gpu.name}, r=32, B=2, L=4096, GA=4, full ckpt) ==="
    )
    rows = compare_qlora_overhead(model, gpu, rank=32, micro_batch=2, seq_len=4096, grad_accum=4)
    hdr = (
        f"{'Mode':<11} {'Deq#':>4} {'Base(G)':>8} {'State(G)':>9} {'Act(G)':>7} "
        f"{'Tot(G)':>8} {'GEMM(ms)':>9} {'Deq(ms)':>8} {'Step(ms)':>9} {'RelSpd':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.mode:<11} {r.dequant_passes:>4d} {r.base_weight_gib:>8.2f} "
            f"{r.lora_state_gib:>9.2f} {r.act_and_logit_gib:>7.2f} "
            f"{r.total_mem_gib:>8.2f} {r.base_gemm_ms:>9.1f} {r.dequant_ms:>8.1f} "
            f"{r.total_step_ms:>9.1f} {r.rel_speed_vs_bf16_lora:>6.2f}x"
        )
    print()


def run_checkpoint_scenario(model_key: str, gpu_key: str) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 3: Gradient Checkpointing Trade-off "
        f"({model.name} on {gpu.name}, r=32, B=2, L=4096, GA=4) ==="
    )
    hdr = (
        f"{'Mode':<10} {'Ckpt':<10} {'Deq#':>4} {'Act(G)':>8} {'Tot(G)':>8} "
        f"{'GEMM(ms)':>9} {'Deq(ms)':>8} {'Step(ms)':>9} {'Status':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for mode in ("bf16_lora", "qlora_dq"):
        for ckpt in ("none", "selective", "full"):
            st = simulate_training_step(
                model, gpu, mode, checkpoint=ckpt, rank=32, micro_batch=2, seq_len=4096, grad_accum=4
            )
            status = "OK" if st.total_mem_gib <= gpu.hbm_gib else "OOM"
            print(
                f"{st.mode:<10} {st.checkpoint:<10} {st.dequant_passes:>4d} "
                f"{st.act_and_logit_gib:>8.2f} {st.total_mem_gib:>8.2f} "
                f"{st.base_gemm_ms:>9.1f} {st.dequant_ms:>8.1f} "
                f"{st.total_step_ms:>9.1f} {status:>6}"
            )
    print()


def run_fit_matrix_scenario() -> None:
    print("=== Scenario 4: Single-GPU Fit Matrix (r=32, B=1, L=4096, GA=4, full ckpt) ===")
    hdr = (
        f"{'GPU':<18} {'Model':<16} {'Mode':<10} {'Mem(GiB)':>9} "
        f"{'HBM':>6} {'Fit':>4} {'Step(ms)':>9} {'$/1M tok':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for e in eval_single_gpu_fit_matrix(seq_len=4096, micro_batch=1, rank=32):
        fit_str = "YES" if e.fits else "OOM"
        print(
            f"{e.gpu_name:<18} {e.model_name:<16} {e.mode:<10} {e.total_mem_gib:>9.2f} "
            f"{e.hbm_gib:>6.0f} {fit_str:>4} {e.step_ms:>9.1f} ${e.usd_per_m_tok:>8.3f}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA and QLoRA ledger simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "rank_sweep", "qlora_overhead", "checkpoint", "fit_matrix"),
        default="all",
    )
    parser.add_argument("--model", choices=tuple(MODELS.keys()), default="llama3-70b")
    parser.add_argument("--gpu", choices=tuple(GPUS.keys()), default="h100-80g")
    args = parser.parse_args()

    if args.scenario in ("all", "rank_sweep"):
        run_rank_sweep_scenario(args.model)
    if args.scenario in ("all", "qlora_overhead"):
        run_qlora_overhead_scenario("qwen3.8-27b", args.gpu)
        run_qlora_overhead_scenario("llama3-70b", "h200-141g")
    if args.scenario in ("all", "checkpoint"):
        run_checkpoint_scenario("qwen3.8-27b", args.gpu)
    if args.scenario in ("all", "fit_matrix"):
        run_fit_matrix_scenario()


if __name__ == "__main__":
    main()
