#!/usr/bin/env python3
"""Post-training memory, FLOPs, step-time, and cluster cost ledger simulator.

Models SFT, DPO, PPO, and GRPO across dense and MoE LLMs using the shared
baselines in common/rl_specs.py. Zero third-party dependencies.

Examples:
    python3 sim_ledger.py --scenario all
    python3 sim_ledger.py --scenario memory --model qwen3.8-27b --gpus 8 --gpu h100-80g
    python3 sim_ledger.py --scenario step_time --model qwen3-8b --gpu h100-80g --group-size 8
    python3 sim_ledger.py --scenario models
    python3 sim_ledger.py --scenario cluster --model llama3-70b --gpu h200-141g
"""

from __future__ import annotations

import argparse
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

# Effective hardware utilization assumptions for steady-state post-training.
DEFAULT_TRAIN_MFU = 0.42
DEFAULT_PREFILL_MFU = 0.55
DEFAULT_DECODE_BW_EFF = 0.65
DEFAULT_COMM_EFF = 0.75
DEFAULT_TAIL_FACTOR = 1.8
DEFAULT_ROLLOUT_MAX_CONC = 16
FRAMEWORK_OVERHEAD_GIB = 3.5

PARADIGMS = ("sft", "dpo", "grpo", "ppo")


@dataclass(frozen=True)
class ParadigmRoles:
    """Trainable and frozen model copies held by each post-training paradigm."""

    name: str
    trainable_copies: int
    frozen_copies: int
    needs_rollout: bool
    default_group_size: int
    description: str


ROLES: dict[str, ParadigmRoles] = {
    "sft": ParadigmRoles(
        name="SFT",
        trainable_copies=1,
        frozen_copies=0,
        needs_rollout=False,
        default_group_size=1,
        description="1x Policy (trainable)",
    ),
    "dpo": ParadigmRoles(
        name="DPO",
        trainable_copies=1,
        frozen_copies=1,
        needs_rollout=False,
        default_group_size=2,
        description="1x Policy + 1x Reference (frozen)",
    ),
    "grpo": ParadigmRoles(
        name="GRPO",
        trainable_copies=1,
        frozen_copies=1,
        needs_rollout=True,
        default_group_size=8,
        description="1x Policy + 1x Reference (group advantage)",
    ),
    "ppo": ParadigmRoles(
        name="PPO",
        trainable_copies=2,
        frozen_copies=2,
        needs_rollout=True,
        default_group_size=1,
        description="Policy + Critic (trainable) + Ref + Reward (frozen)",
    ),
}


@dataclass(frozen=True)
class MemoryBreakdown:
    """Per-GPU memory breakdown in GiB for one post-training setup."""

    paradigm: str
    model_name: str
    gpu_name: str
    world_size: int
    zero_stage: int
    trainable_static_gib: float
    frozen_static_gib: float
    activation_gib: float
    logits_peak_gib: float
    rollout_kv_gib: float
    overhead_gib: float
    total_gib: float
    hbm_gib: float

    @property
    def headroom_gib(self) -> float:
        return self.hbm_gib - self.total_gib

    @property
    def fits(self) -> bool:
        return self.total_gib <= self.hbm_gib


@dataclass(frozen=True)
class StepTimeBreakdown:
    """Wall-clock time breakdown in seconds for one post-training optimizer step."""

    paradigm: str
    model_name: str
    gpu_name: str
    world_size: int
    prompts_per_step: int
    group_size: int
    prompt_len: int
    response_len: int
    rollout_prefill_s: float
    rollout_decode_s: float
    ref_logprob_s: float
    train_step_s: float
    weight_sync_s: float
    total_s: float
    rollout_share_pct: float
    train_tokens_per_step: int
    step_cost_usd: float


def logits_peak_gib(
    model: ModelSpec,
    micro_batch: int,
    seq_len: int,
    fp32_logits: bool = True,
) -> float:
    """Peak memory of unchunked LM-head logits [B, T, V] in GiB.

    With FP32 cross-entropy (4 B) plus softmax/grad buffer (~2x peak), a large
    vocabulary such as 248,320 creates a sharp spike unless chunked.
    """
    bytes_per_elem = 8.0 if fp32_logits else 4.0
    return micro_batch * seq_len * model.vocab_size * bytes_per_elem / GIB


def activation_memory_gib(
    model: ModelSpec,
    micro_batch: int,
    seq_len: int,
    checkpointing: bool = True,
    tp_size: int = 1,
) -> float:
    """Estimate per-GPU Transformer activation footprint in GiB.

    With full gradient checkpointing, only layer input checkpoints (2 * B * T * H)
    persist across L layers plus one active recomputed layer (~34 * B * T * H / tp).
    Without checkpointing, ~34 * B * T * H * L bytes are retained across layers.
    """
    bth = micro_batch * seq_len * model.hidden_size
    if checkpointing:
        saved_checkpoints = 2.0 * bth * model.layers
        active_layer_work = (34.0 * bth) / max(tp_size, 1)
        total_bytes = saved_checkpoints + active_layer_work
    else:
        total_bytes = (34.0 * bth * model.layers) / max(tp_size, 1)
    return total_bytes / GIB


def compute_memory_ledger(
    model: ModelSpec,
    gpu: GpuSpec,
    paradigm: str,
    world_size: int = 8,
    zero_stage: int = 3,
    micro_batch: int = 2,
    prompt_len: int = 1024,
    response_len: int = 1024,
    group_size: int | None = None,
    checkpointing: bool = True,
    chunked_logits: bool = False,
    shard_frozen: bool = True,
) -> MemoryBreakdown:
    """Compute per-GPU HBM footprint across trainable/frozen weights, activations, and KV."""
    role = ROLES[paradigm]
    g = role.default_group_size if group_size is None else group_size
    seq_len = prompt_len + response_len

    # Trainable static states (BF16 weight + BF16 grad + FP32 AdamW master/m/v).
    per_param_train_b = adamw_state_bytes_per_param(zero_stage, world_size)
    trainable_static_gib = (
        role.trainable_copies * model.params_b * 1e9 * per_param_train_b / GIB
    )

    # Frozen reference / reward models (BF16 weights only).
    frozen_div = world_size if (shard_frozen and zero_stage == 3) else 1
    frozen_static_gib = (
        role.frozen_copies * model.params_b * 1e9 * 2.0 / frozen_div / GIB
    )

    # Effective micro-batch in forward/backward: DPO packs chosen + rejected (2x).
    eff_mb = micro_batch * (2 if paradigm == "dpo" else 1)
    act_gib = activation_memory_gib(
        model, eff_mb, seq_len, checkpointing=checkpointing
    )

    # Chunked cross-entropy caps logits peak to ~1/8 of sequence length.
    logit_seq = max(256, seq_len // 8) if chunked_logits else seq_len
    logits_gib = logits_peak_gib(model, eff_mb, logit_seq, fp32_logits=True)

    # Colocated rollout KV cache per GPU during generation.
    if role.needs_rollout:
        rollout_seqs_per_gpu = max(1, (micro_batch * g))
        rollout_kv_gib = (
            rollout_seqs_per_gpu * seq_len * model.kv_bytes_per_token(2.0) / GIB
        )
    else:
        rollout_kv_gib = 0.0

    # In colocated RL, rollout KV peak and training activation peak occur in
    # separate phases; peak HBM takes max(train_dynamic, rollout_kv).
    dynamic_peak_gib = max(act_gib + logits_gib, rollout_kv_gib)
    total_gib = (
        trainable_static_gib
        + frozen_static_gib
        + dynamic_peak_gib
        + FRAMEWORK_OVERHEAD_GIB
    )
    return MemoryBreakdown(
        paradigm=paradigm,
        model_name=model.name,
        gpu_name=gpu.name,
        world_size=world_size,
        zero_stage=zero_stage,
        trainable_static_gib=trainable_static_gib,
        frozen_static_gib=frozen_static_gib,
        activation_gib=act_gib,
        logits_peak_gib=logits_gib,
        rollout_kv_gib=rollout_kv_gib,
        overhead_gib=FRAMEWORK_OVERHEAD_GIB,
        total_gib=total_gib,
        hbm_gib=gpu.hbm_gib,
    )


def compute_step_time(
    model: ModelSpec,
    gpu: GpuSpec,
    paradigm: str,
    world_size: int = 8,
    prompts_per_step: int = 64,
    prompt_len: int = 512,
    response_len: int = 2048,
    group_size: int | None = None,
    checkpointing: bool = True,
    train_mfu: float = DEFAULT_TRAIN_MFU,
    prefill_mfu: float = DEFAULT_PREFILL_MFU,
    decode_bw_eff: float = DEFAULT_DECODE_BW_EFF,
    tail_factor: float = DEFAULT_TAIL_FACTOR,
    max_conc_per_gpu: int = DEFAULT_ROLLOUT_MAX_CONC,
) -> StepTimeBreakdown:
    """Estimate single-step wall-clock time breakdown across rollout, scoring, and train."""
    role = ROLES[paradigm]
    g = role.default_group_size if group_size is None else group_size
    total_seq_len = prompt_len + response_len
    total_seqs = prompts_per_step * g

    eff_train_flops_s = gpu.bf16_tflops * 1e12 * train_mfu * world_size
    eff_prefill_flops_s = gpu.bf16_tflops * 1e12 * prefill_mfu * world_size
    eff_hbm_bw_b_s = gpu.hbm_bw_tb_s * 1e12 * decode_bw_eff

    # 1. Rollout generation (only PPO and GRPO).
    if role.needs_rollout:
        # Prefill prompts once per prompt (prefix-shared across G completions).
        prefill_tokens = prompts_per_step * prompt_len
        prefill_flops = prefill_tokens * model.prefill_flops_per_token()
        rollout_prefill_s = prefill_flops / eff_prefill_flops_s

        # Decode runs in KV-bounded waves per GPU; synchronous batch waits for
        # the longest completion (tail_factor * response_len decode steps).
        seqs_per_gpu = max(1.0, total_seqs / world_size)
        waves = max(1, int((seqs_per_gpu + max_conc_per_gpu - 1) // max_conc_per_gpu))
        conc = min(seqs_per_gpu, float(max_conc_per_gpu))
        avg_kv_len = prompt_len + 0.5 * response_len
        weight_read_b = model.active_weight_gb(2.0) * 1e9
        kv_read_b = conc * avg_kv_len * model.kv_bytes_per_token(2.0)
        decode_step_mem_s = (weight_read_b + kv_read_b) / eff_hbm_bw_b_s
        decode_step_comp_s = (
            conc * model.prefill_flops_per_token()
        ) / (gpu.bf16_tflops * 1e12 * prefill_mfu)
        decode_steps = response_len * tail_factor
        rollout_decode_s = waves * decode_steps * max(decode_step_mem_s, decode_step_comp_s)
    else:
        rollout_prefill_s = 0.0
        rollout_decode_s = 0.0

    # 2. Frozen reference / reward forward scoring (2 * N_active per token).
    # PPO runs Ref + Reward + Old-Policy logprobs; GRPO runs Ref + Old-Policy;
    # DPO runs Ref forward once on chosen + rejected.
    if paradigm == "sft":
        fwd_passes = 0
    elif paradigm == "dpo":
        fwd_passes = 1
    elif paradigm == "grpo":
        fwd_passes = 2
    else:  # ppo
        fwd_passes = 3
    score_tokens = total_seqs * total_seq_len
    ref_logprob_s = (
        fwd_passes * score_tokens * model.prefill_flops_per_token() / eff_prefill_flops_s
    )

    # 3. Trainable backward + update pass (Policy for SFT/DPO/GRPO; Policy+Critic for PPO).
    train_tokens = total_seqs * total_seq_len
    train_flops = (
        role.trainable_copies
        * train_tokens
        * model.training_flops_per_token(checkpointing=checkpointing)
    )
    train_step_s = train_flops / eff_train_flops_s

    # 4. Weight sync from trainer to rollout engine (BF16 total params over NVLink/IB).
    if role.needs_rollout:
        link_bw_b_s = (
            gpu.nvlink_bw_gb_s if world_size <= 8 else gpu.ib_bw_gb_s
        ) * 1e9 * DEFAULT_COMM_EFF
        weight_sync_s = (model.params_b * 1e9 * 2.0) / link_bw_b_s
    else:
        weight_sync_s = 0.0

    total_s = (
        rollout_prefill_s
        + rollout_decode_s
        + ref_logprob_s
        + train_step_s
        + weight_sync_s
    )
    rollout_share_pct = (
        100.0 * (rollout_prefill_s + rollout_decode_s) / total_s
        if total_s > 0
        else 0.0
    )
    step_cost_usd = (total_s / 3600.0) * world_size * gpu.hourly_usd

    return StepTimeBreakdown(
        paradigm=paradigm,
        model_name=model.name,
        gpu_name=gpu.name,
        world_size=world_size,
        prompts_per_step=prompts_per_step,
        group_size=g,
        prompt_len=prompt_len,
        response_len=response_len,
        rollout_prefill_s=rollout_prefill_s,
        rollout_decode_s=rollout_decode_s,
        ref_logprob_s=ref_logprob_s,
        train_step_s=train_step_s,
        weight_sync_s=weight_sync_s,
        total_s=total_s,
        rollout_share_pct=rollout_share_pct,
        train_tokens_per_step=train_tokens,
        step_cost_usd=step_cost_usd,
    )


def minimum_gpus_to_fit(
    model: ModelSpec,
    gpu: GpuSpec,
    paradigm: str,
    zero_stage: int = 3,
    micro_batch: int = 2,
    prompt_len: int = 1024,
    response_len: int = 1024,
    chunked_logits: bool = True,
) -> int:
    """Return smallest power-of-2 GPU count (up to 512) where memory fits HBM."""
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        mb = compute_memory_ledger(
            model,
            gpu,
            paradigm,
            world_size=n,
            zero_stage=zero_stage,
            micro_batch=micro_batch,
            prompt_len=prompt_len,
            response_len=response_len,
            chunked_logits=chunked_logits,
        )
        if mb.fits:
            return n
    return 512


def run_memory_scenario(
    model_key: str,
    gpu_key: str,
    world_size: int,
    zero_stage: int,
    prompt_len: int,
    response_len: int,
) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 1: Per-GPU Memory Ledger ({model.name} on "
        f"{world_size}x {gpu.name}, ZeRO-{zero_stage}, L={prompt_len + response_len}) ==="
    )
    header = (
        f"{'Paradigm':<8} {'Train(GiB)':>10} {'Froz(GiB)':>10} {'Act(GiB)':>9} "
        f"{'Logit(GiB)':>10} {'KV(GiB)':>8} {'Total(GiB)':>11} {'Margin':>9} {'Status':>6}"
    )
    print(header)
    print("-" * len(header))
    for p in PARADIGMS:
        m = compute_memory_ledger(
            model,
            gpu,
            p,
            world_size=world_size,
            zero_stage=zero_stage,
            micro_batch=2,
            prompt_len=prompt_len,
            response_len=response_len,
            checkpointing=True,
            chunked_logits=False,
        )
        status = "OK" if m.fits else "OOM"
        print(
            f"{m.paradigm.upper():<8} {m.trainable_static_gib:>10.2f} "
            f"{m.frozen_static_gib:>10.2f} {m.activation_gib:>9.2f} "
            f"{m.logits_peak_gib:>10.2f} {m.rollout_kv_gib:>8.2f} "
            f"{m.total_gib:>11.2f} {m.headroom_gib:>+9.2f} {status:>6}"
        )
    print()


def run_step_time_scenario(
    model_key: str,
    gpu_key: str,
    world_size: int,
    prompts_per_step: int,
    prompt_len: int,
    response_len: int,
    group_size: int,
) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 2: Single-Step Wall-Clock & Cost ({model.name} on "
        f"{world_size}x {gpu.name}, prompts={prompts_per_step}, "
        f"P={prompt_len}, R={response_len}) ==="
    )
    header = (
        f"{'Paradigm':<8} {'G':>3} {'Prefill(s)':>10} {'Decode(s)':>10} "
        f"{'RefFwd(s)':>10} {'Train(s)':>9} {'Sync(s)':>8} "
        f"{'Total(s)':>9} {'Roll%':>7} {'$/step':>8}"
    )
    print(header)
    print("-" * len(header))
    for p in PARADIGMS:
        g = group_size if p == "grpo" else ROLES[p].default_group_size
        st = compute_step_time(
            model,
            gpu,
            p,
            world_size=world_size,
            prompts_per_step=prompts_per_step,
            prompt_len=prompt_len,
            response_len=response_len,
            group_size=g,
        )
        print(
            f"{p.upper():<8} {st.group_size:>3d} {st.rollout_prefill_s:>10.2f} "
            f"{st.rollout_decode_s:>10.2f} {st.ref_logprob_s:>10.2f} "
            f"{st.train_step_s:>9.2f} {st.weight_sync_s:>8.2f} "
            f"{st.total_s:>9.2f} {st.rollout_share_pct:>6.1f}% "
            f"${st.step_cost_usd:>7.4f}"
        )

    print(f"\n--- GRPO Group-Size Sweep ({model.name} on {world_size}x {gpu.name}) ---")
    g_hdr = (
        f"{'G':>4} {'Decode(s)':>10} {'RefFwd(s)':>10} {'Train(s)':>9} "
        f"{'Total(s)':>9} {'Roll%':>7} {'Tok/step':>10} {'$/step':>8}"
    )
    print(g_hdr)
    print("-" * len(g_hdr))
    for g in (1, 2, 4, 8, 16, 32):
        st = compute_step_time(
            model,
            gpu,
            "grpo",
            world_size=world_size,
            prompts_per_step=prompts_per_step,
            prompt_len=prompt_len,
            response_len=response_len,
            group_size=g,
        )
        print(
            f"{g:>4d} {st.rollout_decode_s:>10.2f} {st.ref_logprob_s:>10.2f} "
            f"{st.train_step_s:>9.2f} {st.total_s:>9.2f} {st.rollout_share_pct:>6.1f}% "
            f"{st.train_tokens_per_step:>10d} ${st.step_cost_usd:>7.4f}"
        )
    print()


def run_models_scenario() -> None:
    print("=== Scenario 3: 5 Reference Models Post-Training Baselines (T=2048, B=2) ===")
    header = (
        f"{'Model':<18} {'TotalB':>7} {'ActB':>6} {'KV(KiB/t)':>10} "
        f"{'SFT16B(G)':>10} {'PPO36B(G)':>10} {'Logit(GiB)':>11} {'8N(GF/t)':>9}"
    )
    print(header)
    print("-" * len(header))
    for m in MODELS.values():
        kv_kib = m.kv_bytes_per_token(2.0) / 1024.0
        sft_static_gib = m.params_b * 1e9 * 16.0 / GIB
        ppo_static_gib = m.params_b * 1e9 * 36.0 / GIB
        logit_gib = logits_peak_gib(m, micro_batch=2, seq_len=2048, fp32_logits=True)
        flops_g = m.training_flops_per_token(checkpointing=True) / 1e9
        print(
            f"{m.name:<18} {m.params_b:>7.2f} {m.active_params_b:>6.2f} "
            f"{kv_kib:>10.1f} {sft_static_gib:>10.1f} {ppo_static_gib:>10.1f} "
            f"{logit_gib:>11.2f} {flops_g:>9.1f}"
        )
    print()


def run_cluster_scenario(model_key: str, gpu_key: str) -> None:
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    print(
        f"=== Scenario 4: Cluster Sizing & 500-Step Budget ({model.name}, "
        f"ZeRO-3 + Chunked Logits, L=2048) ==="
    )
    header = (
        f"{'GPU':<18} {'Paradigm':<8} {'MinGPU':>7} {'Step(s)':>9} "
        f"{'Roll%':>7} {'500-Step($)':>12}"
    )
    print(header)
    print("-" * len(header))
    for gk in ("rtx-pro-6000", "h100-80g", "h200-141g", "b200-180g"):
        g_spec = GPUS[gk]
        for p in ("sft", "dpo", "grpo", "ppo"):
            min_n = minimum_gpus_to_fit(
                model,
                g_spec,
                p,
                zero_stage=3,
                micro_batch=2,
                prompt_len=1024,
                response_len=1024,
                chunked_logits=True,
            )
            st = compute_step_time(
                model,
                g_spec,
                p,
                world_size=min_n,
                prompts_per_step=64,
                prompt_len=1024,
                response_len=1024,
            )
            budget = st.step_cost_usd * 500.0
            print(
                f"{g_spec.name:<18} {p.upper():<8} {min_n:>7d} {st.total_s:>9.2f} "
                f"{st.rollout_share_pct:>6.1f}% ${budget:>11.2f}"
            )
    print(f"Selected focus GPU: {gpu.name} ({gpu.hbm_gib:.0f} GiB, ${gpu.hourly_usd:.2f}/h)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-training ledger simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "memory", "step_time", "models", "cluster"),
        default="all",
    )
    parser.add_argument("--model", choices=tuple(MODELS.keys()), default="qwen3.8-27b")
    parser.add_argument("--gpu", choices=tuple(GPUS.keys()), default="h100-80g")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--zero", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--response-len", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()

    if args.scenario in ("all", "memory"):
        run_memory_scenario(
            "qwen3-8b", args.gpu, args.gpus, args.zero, args.prompt_len, args.response_len
        )
        run_memory_scenario(
            args.model, args.gpu, args.gpus, args.zero, args.prompt_len, args.response_len
        )
    if args.scenario in ("all", "step_time"):
        run_step_time_scenario(
            args.model,
            args.gpu,
            args.gpus,
            args.prompts,
            args.prompt_len,
            args.response_len,
            args.group_size,
        )
    if args.scenario in ("all", "models"):
        run_models_scenario()
    if args.scenario in ("all", "cluster"):
        run_cluster_scenario(args.model, args.gpu)


if __name__ == "__main__":
    main()
