"""Shared model, GPU, and post-training ledger baselines for zero-to-rl.

All numbers are deterministic engineering baselines (pure Python standard library)
shared across chapter simulators so memory, FLOPs, and bandwidth calculations
stay consistent across the 18 chapters.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1024**3
MIB = 1024**2
GB = 10**9


@dataclass(frozen=True)
class ModelSpec:
    """Architecture and parameter budget for a reference LLM."""

    name: str
    params_b: float
    active_params_b: float
    layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    intermediate_size: int
    is_moe: bool = False
    num_experts: int = 1
    top_k: int = 1
    kv_latent_dim: int | None = None  # MLA per-layer cached dim (e.g. 512 latent + 64 RoPE = 576)

    def kv_bytes_per_token(self, dtype_bytes: float = 2.0) -> float:
        """Exact KV cache bytes per token across all layers.

        For standard MHA/GQA models: 2 * L * n_kv * head_dim * dtype_bytes.
        For MLA models (kv_latent_dim set): L * kv_latent_dim * dtype_bytes.
        """
        if self.kv_latent_dim is not None:
            return float(self.layers * self.kv_latent_dim) * dtype_bytes
        return 2.0 * self.layers * self.num_kv_heads * self.head_dim * dtype_bytes

    def weight_gib(self, bytes_per_param: float = 2.0) -> float:
        """Model weight footprint in GiB."""
        return self.params_b * 1e9 * bytes_per_param / GIB

    def active_weight_gb(self, bytes_per_param: float = 2.0) -> float:
        """Active weight bytes read per decode step in decimal GB."""
        return self.active_params_b * bytes_per_param

    def training_flops_per_token(self, checkpointing: bool = True) -> float:
        """Approximate training FLOPs/token: 6*N_active (8*N_active with recompute)."""
        coeff = 8.0 if checkpointing else 6.0
        return coeff * self.active_params_b * 1e9

    def prefill_flops_per_token(self) -> float:
        """Forward-only FLOPs/token: 2*N_active."""
        return 2.0 * self.active_params_b * 1e9


@dataclass(frozen=True)
class GpuSpec:
    """Hardware compute, HBM, and interconnect baseline for a single GPU."""

    name: str
    hbm_gib: float
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float
    nvlink_bw_gb_s: float
    ib_bw_gb_s: float
    hourly_usd: float


MODELS: dict[str, ModelSpec] = {
    "qwen3-8b": ModelSpec(
        name="Qwen3-8B",
        params_b=8.19,
        active_params_b=8.19,
        layers=36,
        hidden_size=4096,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        intermediate_size=12288,
    ),
    "qwen3.8-27b": ModelSpec(
        name="Qwen3.8-27B",
        params_b=27.0,
        active_params_b=27.0,
        layers=64,
        hidden_size=5120,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=17408,
    ),
    "qwen3.5-35b-a3b": ModelSpec(
        name="Qwen3.5-35B-A3B",
        params_b=35.0,
        active_params_b=3.0,
        layers=40,
        hidden_size=2048,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=512,
        is_moe=True,
        num_experts=256,
        top_k=8,
    ),
    "llama3-70b": ModelSpec(
        name="Llama-3-70B",
        params_b=70.6,
        active_params_b=70.6,
        layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        intermediate_size=28672,
    ),
    "deepseek-v3-671b": ModelSpec(
        name="DeepSeek-V3-671B",
        params_b=671.0,
        active_params_b=37.0,
        layers=61,
        hidden_size=7168,
        num_q_heads=128,
        num_kv_heads=128,
        head_dim=128,
        vocab_size=129280,
        intermediate_size=2048,
        is_moe=True,
        num_experts=256,
        top_k=8,
        kv_latent_dim=576,  # MLA: d_c=512 + d_R=64 per layer (70,272 B/tok = 68.625 KiB/tok in BF16)
    ),
}

GPUS: dict[str, GpuSpec] = {
    "rtx-pro-6000": GpuSpec(
        name="RTX PRO 6000 96G",
        hbm_gib=96.0,
        hbm_bw_tb_s=1.792,
        bf16_tflops=500.0,
        fp8_tflops=1000.0,
        # Workstation PCIe Gen5 x16 intra-node interconnect (no NVLink bridge)
        nvlink_bw_gb_s=64.0,
        ib_bw_gb_s=25.0,
        hourly_usd=1.40,
    ),
    "h100-80g": GpuSpec(
        name="H100 SXM 80G",
        hbm_gib=80.0,
        hbm_bw_tb_s=3.35,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        nvlink_bw_gb_s=450.0,
        ib_bw_gb_s=50.0,
        hourly_usd=2.80,
    ),
    "h200-141g": GpuSpec(
        name="H200 SXM 141G",
        hbm_gib=141.0,
        hbm_bw_tb_s=4.80,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        nvlink_bw_gb_s=450.0,
        ib_bw_gb_s=50.0,
        hourly_usd=3.60,
    ),
    "b200-180g": GpuSpec(
        name="B200 SXM 180G",
        hbm_gib=180.0,
        hbm_bw_tb_s=8.00,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        nvlink_bw_gb_s=900.0,
        ib_bw_gb_s=100.0,
        hourly_usd=5.20,
    ),
}


def adamw_state_bytes_per_param(zero_stage: int = 3, world_size: int = 8) -> float:
    """Per-GPU static bytes per trainable parameter for BF16 + FP32 AdamW.

    Total unsharded = 2 (BF16 weight) + 2 (BF16 grad) + 12 (FP32 master+m+v) = 16 B/param.
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if zero_stage == 0:
        return 16.0
    if zero_stage == 1:
        return 4.0 + 12.0 / world_size
    if zero_stage == 2:
        return 2.0 + 14.0 / world_size
    if zero_stage == 3:
        return 16.0 / world_size
    raise ValueError(f"unsupported zero_stage: {zero_stage}")
