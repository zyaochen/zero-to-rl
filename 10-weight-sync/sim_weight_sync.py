#!/usr/bin/env python3
"""Weight synchronization and NCCL broadcast ledger simulator for RL-10.

Models the three-phase overhead of syncing updated Actor weights from a training
engine (FSDP2 / Megatron) to inference rollout engines (vLLM / SGLang):
  1. Train-side parameter gather (AllGather / unshard) and dtype cast/quantize
  2. Transport & topology reshard (CUDA IPC colocate, NCCL broadcast, P2P, disk)
  3. Inference engine wake/flush/reload overhead

Pure Python 3.10+ standard library; imports shared baselines from common/rl_specs.py.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.rl_specs import GB, GIB, GPUS, MODELS, GpuSpec, ModelSpec

# Effective bandwidth utilization factors for realistic collectives and I/O.
NVLINK_COLLECTIVE_EFF = 0.80  # ~360 GB/s effective out of 450 GB/s H100 NVLink
IB_COLLECTIVE_EFF = 0.82      # ~41 GB/s effective per 400G rail
HBM_COPY_EFF = 0.75           # Effective HBM streaming efficiency for cast/quant
DISK_FS_BW_GB_S = 12.0        # Shared parallel filesystem write/read per node


@dataclass(frozen=True)
class PayloadSpec:
    """Serialized weight payload characteristics for a sync mode."""

    mode: str
    bytes_per_param: float
    total_bytes: float
    total_gib: float
    scale_overhead_pct: float


@dataclass(frozen=True)
class SyncBreakdown:
    """Detailed latency and memory breakdown for one weight sync event."""

    model_name: str
    gpu_name: str
    transport: str
    dtype_mode: str
    payload_gib: float
    num_buckets: int
    t_gather_s: float
    t_cast_s: float
    t_transport_s: float
    t_engine_s: float
    t_total_s: float
    peak_buffer_gib: float
    eff_bw_gb_s: float


def compute_payload(
    model: ModelSpec,
    dtype_mode: str = "bf16",
    lora_rank: int = 64,
) -> PayloadSpec:
    """Compute total weight bytes that must be synchronized across engines.

    Note: For MoE models, ALL experts are updated/routed across steps, so full
    parameter count (params_b) must be synced rather than active_params_b.
    """
    if dtype_mode == "bf16":
        bpp = 2.0
        scale_pct = 0.0
        total_bytes = model.params_b * 1e9 * bpp
    elif dtype_mode == "fp8":
        # 1 B FP8 E4M3 weight + 1 FP32 scale per 128x128 block (~0.02 B/param)
        bpp = 1.02
        scale_pct = 2.0
        total_bytes = model.params_b * 1e9 * bpp
    elif dtype_mode == "lora":
        # Exact all-7-linear-projection LoRA parameter count aligned with RL-03:
        # Attention (q, k, v, o) + SwiGLU FFN (gate, up, down) * num_experts.
        if lora_rank < 1:
            raise ValueError("lora_rank must be >= 1")
        h = model.hidden_size
        q_dim = model.num_q_heads * model.head_dim
        kv_dim = model.num_kv_heads * model.head_dim
        inter = model.intermediate_size
        attn_params = (
            lora_rank * (h + q_dim)
            + 2 * lora_rank * (h + kv_dim)
            + lora_rank * (q_dim + h)
        )
        experts = model.num_experts if model.is_moe else 1
        mlp_params = experts * 3 * lora_rank * (h + inter)
        lora_params = float(model.layers * (attn_params + mlp_params))
        bpp = 2.0
        scale_pct = 0.0
        total_bytes = lora_params * bpp
    else:
        raise ValueError(f"unsupported dtype_mode: {dtype_mode}")

    return PayloadSpec(
        mode=dtype_mode,
        bytes_per_param=bpp,
        total_bytes=total_bytes,
        total_gib=total_bytes / GIB,
        scale_overhead_pct=scale_pct,
    )


def simulate_weight_sync(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    transport: str = "colocate_ipc",
    dtype_mode: str = "bf16",
    train_gpus: int = 32,
    infer_gpus: int = 32,
    tp_train: int = 4,
    tp_infer: int = 8,
    zero_stage: int = 3,
    num_buckets: int = 16,
    lora_rank: int = 64,
    nics_per_node: int = 8,
    gpus_per_node: int = 8,
) -> SyncBreakdown:
    """Simulate 3-phase weight synchronization latency and peak temporary buffer.

    Supported transports:
      - colocate_ipc: Actor & Rollout share the same GPUs (HybridEngine / CUDA IPC)
      - disagg_nccl_bcast: Disaggregated pools, pipelined NCCL tree broadcast over IB
      - disagg_p2p_reshard: Disaggregated pools, direct M->N P2P RDMA resharding
      - checkpoint_disk: Save safetensors to shared FS and reload into rollout engine
    """
    if num_buckets < 1:
        raise ValueError("num_buckets must be >= 1")
    if tp_train < 1 or tp_infer < 1 or train_gpus < tp_train or infer_gpus < tp_infer:
        raise ValueError("invalid GPU or TP configuration")

    payload = compute_payload(model, dtype_mode=dtype_mode, lora_rank=lora_rank)
    total_bytes = payload.total_bytes
    tp_mismatch = tp_train != tp_infer

    # --- Phase 1: Train-side unshard (AllGather) + dtype cast/quantize ---
    # Each training DP group holds shards of (total_bytes / tp_train).
    dp_train = max(1, train_gpus // tp_train)
    shard_group_bytes = total_bytes / tp_train
    gather_uses_ib = False

    if zero_stage == 3 and dp_train > 1:
        intra_dp = min(dp_train, max(1, gpus_per_node // min(tp_train, gpus_per_node)))
        if transport == "colocate_ipc":
            # Colocated HybridEngine (e.g. verl FSDP2 HSDP) shards weights within a
            # node or local shard domain so unsharding stays on high-speed NVLink.
            eff_dp = max(2, intra_dp)
            gather_bytes = shard_group_bytes * (eff_dp - 1) / eff_dp
            gather_bw = gpu.nvlink_bw_gb_s * NVLINK_COLLECTIVE_EFF * GB
            alpha_gather = 1.5e-5
        elif dp_train <= intra_dp:
            gather_bytes = shard_group_bytes * (dp_train - 1) / dp_train
            gather_bw = gpu.nvlink_bw_gb_s * NVLINK_COLLECTIVE_EFF * GB
            alpha_gather = 1.5e-5
        else:
            # Cross-node FSDP AllGather runs over InfiniBand / RoCE.
            gather_uses_ib = True
            gather_bytes = shard_group_bytes * (dp_train - 1) / dp_train
            gather_bw = gpu.ib_bw_gb_s * IB_COLLECTIVE_EFF * GB
            alpha_gather = 8.0e-5
        t_gather = gather_bytes / gather_bw + num_buckets * alpha_gather
    else:
        t_gather = 0.0

    # HBM read FP32 master (4B) + write BF16/FP8 (bpp) per rank's owned/gathered slice.
    hbm_bw_bytes = gpu.hbm_bw_tb_s * 1e12 * HBM_COPY_EFF
    cast_read_factor = 4.0 / payload.bytes_per_param  # FP32 master -> target dtype
    cast_bytes_per_gpu = (total_bytes / min(tp_train, train_gpus)) * (1.0 + cast_read_factor)
    # FP8 online blockwise quantization adds ~1.35x HBM/compute pass overhead.
    quant_factor = 1.35 if dtype_mode == "fp8" else 1.0
    t_cast = (cast_bytes_per_gpu * quant_factor) / hbm_bw_bytes

    # --- Phase 2: Cross-engine transport & topology reshard ---
    infer_replicas = max(1, infer_gpus // tp_infer)
    infer_shard_bytes = total_bytes / tp_infer

    if transport == "colocate_ipc":
        # Same physical GPUs: if TP matches, CUDA IPC handle / local HBM copy only;
        # if TP mismatches, intra-node NVLink reshard (AllGather + slice).
        if not tp_mismatch:
            # Local HBM copy / zero-copy pointer swap + metadata sync.
            t_tx = (infer_shard_bytes * 2.0) / hbm_bw_bytes + 0.002 * num_buckets / 16.0
        else:
            nv_bw = gpu.nvlink_bw_gb_s * NVLINK_COLLECTIVE_EFF * GB
            reshard_bytes = total_bytes * (1.0 - 1.0 / max(tp_train, tp_infer))
            t_tx = reshard_bytes / nv_bw + 0.0015 * num_buckets
        t_engine = 0.08 if dtype_mode != "lora" else 0.015  # wake/update tensor metadata
        peak_buf_bytes = (total_bytes / tp_infer) / num_buckets * (1.5 if tp_mismatch else 1.1)

    elif transport == "disagg_nccl_bcast":
        # Disaggregated: broadcast from training sender group to infer_replicas over IB.
        # Parallelized across min(tp_infer, nics_per_node) rails per node.
        active_rails = min(tp_infer, nics_per_node)
        agg_ib_bw = active_rails * gpu.ib_bw_gb_s * IB_COLLECTIVE_EFF * GB
        # Pipelined tree broadcast: bandwidth term + tree depth latency penalty.
        tree_hops = max(1, math.ceil(math.log2(infer_replicas + 1)))
        # Multi-replica tree has slight pipeline efficiency loss (~4% per hop).
        hop_eff = 1.0 / (1.0 + 0.04 * (tree_hops - 1))
        reshard_penalty = 1.18 if tp_mismatch else 1.0
        t_tx = (total_bytes * reshard_penalty) / (agg_ib_bw * hop_eff) + tree_hops * num_buckets * 4e-5
        t_engine = 0.06 if dtype_mode != "lora" else 0.012  # flush prefix cache + load
        peak_buf_bytes = (total_bytes / tp_infer) / num_buckets * 1.35

    elif transport == "disagg_p2p_reshard":
        # Direct M->N P2P RDMA send/recv without collective tree (suffers fan-out
        # congestion when infer_replicas > dp_train).
        active_rails = min(tp_infer, nics_per_node)
        agg_ib_bw = active_rails * gpu.ib_bw_gb_s * IB_COLLECTIVE_EFF * GB
        fanout = max(1.0, infer_replicas / max(1, dp_train))
        # Congestion degrades effective IB throughput when fanout > 1.
        congestion_factor = fanout * (1.0 + 0.15 * max(0.0, fanout - 1.0))
        reshard_penalty = 1.18 if tp_mismatch else 1.0
        t_tx = (total_bytes * reshard_penalty * congestion_factor) / agg_ib_bw + num_buckets * 1.2e-4
        t_engine = 0.06 if dtype_mode != "lora" else 0.012
        peak_buf_bytes = (total_bytes / tp_infer) / num_buckets * 1.5

    elif transport == "checkpoint_disk":
        # Save full model to shared parallel FS + barrier + reload across all replicas.
        # Multi-replica read contention scales sub-linearly on shared FS.
        write_s = total_bytes / (DISK_FS_BW_GB_S * GB)
        read_contention = 1.0 + 0.35 * math.log2(max(1, infer_replicas))
        read_s = (total_bytes * read_contention) / (DISK_FS_BW_GB_S * GB)
        t_tx = write_s + read_s
        t_engine = 1.20 if dtype_mode != "lora" else 0.15  # file open, safetensors parse
        # Disk sync cannot stream per bucket cleanly; holds full shard buffer.
        peak_buf_bytes = total_bytes / tp_infer
    else:
        raise ValueError(f"unsupported transport: {transport}")

    # --- Bucketed pipeline overlap between Phase 1 (gather+cast) and Phase 2 (tx) ---
    t_stage1 = t_gather + t_cast
    if transport == "checkpoint_disk" or num_buckets == 1:
        # Strict serial execution when num_buckets == 1 or disk-based.
        t_pipelined = t_stage1 + t_tx
    else:
        # When both Phase 1 (cross-node FSDP gather) and Phase 2 (disagg IB broadcast)
        # share the same sender IB TX fabric, contention stretches the overlapped body.
        ib_contention = 1.25 if (gather_uses_ib and transport.startswith("disagg_")) else 1.0
        # Classic bucketed pipeline bound: max(T1, T2) + min(T1, T2) / B (scaled by NIC contention)
        t_pipelined = min(
            t_stage1 + t_tx,
            (max(t_stage1, t_tx) + min(t_stage1, t_tx) / num_buckets) * ib_contention,
        )

    t_total = t_pipelined + t_engine
    eff_bw_gb_s = (total_bytes / GB) / t_total if t_total > 0 else 0.0

    return SyncBreakdown(
        model_name=model.name,
        gpu_name=gpu.name,
        transport=transport,
        dtype_mode=dtype_mode,
        payload_gib=payload.total_gib,
        num_buckets=num_buckets,
        t_gather_s=t_gather,
        t_cast_s=t_cast,
        t_transport_s=t_tx,
        t_engine_s=t_engine,
        t_total_s=t_total,
        peak_buffer_gib=peak_buf_bytes / GIB,
        eff_bw_gb_s=eff_bw_gb_s,
    )


def scenario_payload() -> list[dict[str, object]]:
    """Scenario 1: Compare sync payload across 5 models (BF16 vs FP8 vs LoRA)."""
    rows: list[dict[str, object]] = []
    print("\n=== Scenario 1: Weight Sync Payload Ledger (Dense vs MoE, BF16 vs FP8 vs LoRA r=64) ===")
    header = (
        f"{'Model':<18} {'Params(B)':>9} {'Active(B)':>9} {'Sync/Act':>8} "
        f"{'BF16(GiB)':>10} {'FP8(GiB)':>9} {'LoRA(GiB)':>10} {'LoRA%':>7}"
    )
    print(header)
    print("-" * len(header))
    for key in ("qwen3-8b", "qwen3.8-27b", "qwen3.5-35b-a3b", "llama3-70b", "deepseek-v3-671b"):
        m = MODELS[key]
        p_bf16 = compute_payload(m, "bf16")
        p_fp8 = compute_payload(m, "fp8")
        p_lora = compute_payload(m, "lora", lora_rank=64)
        ratio = m.params_b / m.active_params_b
        lora_pct = 100.0 * p_lora.total_bytes / p_bf16.total_bytes
        print(
            f"{m.name:<18} {m.params_b:>9.2f} {m.active_params_b:>9.2f} {ratio:>7.1f}x "
            f"{p_bf16.total_gib:>10.2f} {p_fp8.total_gib:>9.2f} {p_lora.total_gib:>10.3f} {lora_pct:>6.2f}%"
        )
        rows.append(
            {
                "model": m.name,
                "bf16_gib": p_bf16.total_gib,
                "fp8_gib": p_fp8.total_gib,
                "lora_gib": p_lora.total_gib,
                "sync_to_active_ratio": ratio,
            }
        )
    return rows


def scenario_topology() -> list[SyncBreakdown]:
    """Scenario 2: Compare 4 transport paths for Llama-3-70B on 64xH100 (BF16 vs FP8)."""
    model = MODELS["llama3-70b"]
    gpu = GPUS["h100-80g"]
    results: list[SyncBreakdown] = []
    print("\n=== Scenario 2: Four Sync Paths on 64xH100 (Llama-3-70B, Train TP=4 -> Infer TP=8, 16T+48I Disagg, 16 Buckets) ===")
    header = (
        f"{'Transport':<20} {'Dtype':<6} {'Payload':>8} {'Gather':>7} {'Cast':>6} "
        f"{'Tx(s)':>7} {'Total(s)':>9} {'PeakBuf':>8} {'EffBW':>9}"
    )
    print(header)
    print("-" * len(header))
    configs = [
        ("colocate_ipc", "bf16", 64, 64, 4, 8),
        ("colocate_ipc", "fp8", 64, 64, 4, 8),
        ("disagg_nccl_bcast", "bf16", 16, 48, 4, 8),
        ("disagg_nccl_bcast", "fp8", 16, 48, 4, 8),
        ("disagg_p2p_reshard", "bf16", 16, 48, 4, 8),
        ("checkpoint_disk", "bf16", 16, 48, 4, 8),
    ]
    for transport, dtype, tg, ig, tpt, tpi in configs:
        res = simulate_weight_sync(
            model,
            gpu,
            transport=transport,
            dtype_mode=dtype,
            train_gpus=tg,
            infer_gpus=ig,
            tp_train=tpt,
            tp_infer=tpi,
            zero_stage=3,
            num_buckets=16,
        )
        results.append(res)
        print(
            f"{res.transport:<20} {res.dtype_mode:<6} {res.payload_gib:>6.1f}G "
            f"{res.t_gather_s:>6.3f}s {res.t_cast_s:>5.3f}s {res.t_transport_s:>6.3f}s "
            f"{res.t_total_s:>8.3f}s {res.peak_buffer_gib:>6.2f}G {res.eff_bw_gb_s:>6.1f}GB/s"
        )
    return results


def scenario_bucket() -> list[SyncBreakdown]:
    """Scenario 3: Bucketed streaming sweep for Llama-3-70B disagg NCCL broadcast."""
    model = MODELS["llama3-70b"]
    gpu = GPUS["h100-80g"]
    results: list[SyncBreakdown] = []
    print("\n=== Scenario 3: Bucketed Layer-wise Streaming Sweep (Llama-3-70B BF16, 64xH100 16T+48I Disagg Bcast) ===")
    header = (
        f"{'Buckets':>8} {'Gather+Cast':>12} {'Transport':>10} {'Total(s)':>9} "
        f"{'Speedup':>8} {'PeakBuf(GiB)':>13}"
    )
    print(header)
    print("-" * len(header))
    baseline_s: float | None = None
    for b in (1, 2, 4, 8, 16, 32, 64):
        res = simulate_weight_sync(
            model,
            gpu,
            transport="disagg_nccl_bcast",
            dtype_mode="bf16",
            train_gpus=16,
            infer_gpus=48,
            tp_train=4,
            tp_infer=8,
            zero_stage=3,
            num_buckets=b,
        )
        if baseline_s is None:
            baseline_s = res.t_total_s
        speedup = baseline_s / res.t_total_s
        results.append(res)
        print(
            f"{b:>8d} {res.t_gather_s + res.t_cast_s:>11.3f}s {res.t_transport_s:>9.3f}s "
            f"{res.t_total_s:>8.3f}s {speedup:>7.2f}x {res.peak_buffer_gib:>12.2f}"
        )
    return results


def scenario_step_budget() -> list[dict[str, object]]:
    """Scenario 4: Sync overhead fraction of RL step time across Dense 70B and MoE 671B."""
    rows: list[dict[str, object]] = []
    print("\n=== Scenario 4: Sync Overhead Share of RL Step Time (Step=60s vs 180s) ===")
    header = (
        f"{'Case':<34} {'Sync(s)':>8} {'% @60s':>8} {'% @180s':>9} {'Sync Every K=2 @60s':>20}"
    )
    print(header)
    print("-" * len(header))
    cases = [
        ("Llama-3-70B BF16 Colocate IPC", MODELS["llama3-70b"], GPUS["h100-80g"], "colocate_ipc", "bf16", 64, 64, 4, 8),
        ("Llama-3-70B BF16 Disagg Bcast", MODELS["llama3-70b"], GPUS["h100-80g"], "disagg_nccl_bcast", "bf16", 16, 48, 4, 8),
        ("Llama-3-70B FP8 Disagg Bcast", MODELS["llama3-70b"], GPUS["h100-80g"], "disagg_nccl_bcast", "fp8", 16, 48, 4, 8),
        ("Llama-3-70B BF16 Disk Ckpt", MODELS["llama3-70b"], GPUS["h100-80g"], "checkpoint_disk", "bf16", 16, 48, 4, 8),
        ("DeepSeek-V3-671B BF16 Disagg", MODELS["deepseek-v3-671b"], GPUS["h200-141g"], "disagg_nccl_bcast", "bf16", 128, 128, 8, 8),
        ("DeepSeek-V3-671B FP8 Disagg", MODELS["deepseek-v3-671b"], GPUS["h200-141g"], "disagg_nccl_bcast", "fp8", 128, 128, 8, 8),
        ("DeepSeek-V3-671B LoRA Disagg", MODELS["deepseek-v3-671b"], GPUS["h200-141g"], "disagg_nccl_bcast", "lora", 128, 128, 8, 8),
    ]
    for label, m, g, tr, dt, tg, ig, tpt, tpi in cases:
        res = simulate_weight_sync(
            m, g, transport=tr, dtype_mode=dt, train_gpus=tg, infer_gpus=ig,
            tp_train=tpt, tp_infer=tpi, zero_stage=3, num_buckets=16,
        )
        pct_60 = 100.0 * res.t_total_s / 60.0
        pct_180 = 100.0 * res.t_total_s / 180.0
        pct_k2 = pct_60 / 2.0
        print(f"{label:<34} {res.t_total_s:>7.3f}s {pct_60:>7.2f}% {pct_180:>8.2f}% {pct_k2:>19.2f}%")
        rows.append({"case": label, "sync_s": res.t_total_s, "pct_60": pct_60, "pct_180": pct_180})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-10 Weight Sync & NCCL Broadcast Simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "payload", "topology", "bucket", "step_budget"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "payload"):
        scenario_payload()
    if args.scenario in ("all", "topology"):
        scenario_topology()
    if args.scenario in ("all", "bucket"):
        scenario_bucket()
    if args.scenario in ("all", "step_budget"):
        scenario_step_budget()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
