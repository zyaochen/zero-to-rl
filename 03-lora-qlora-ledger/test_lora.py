"""Unit tests for 03-lora-qlora-ledger/sim_lora.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_lora import (
    BF16_BYTES,
    NF4_BYTES,
    NF4_DQ_BYTES,
    compare_qlora_overhead,
    estimate_activation_and_logits_gib,
    eval_rank_row,
    eval_single_gpu_fit_matrix,
    lora_trainable_params,
    simulate_training_step,
)

from common.rl_specs import GIB, GPUS, MODELS


class TestLoraQloraLedger(unittest.TestCase):
    def test_nf4_and_double_quant_bitwidths(self) -> None:
        self.assertAlmostEqual(BF16_BYTES, 2.0, places=6)
        self.assertAlmostEqual(NF4_BYTES * 8.0, 4.5, places=6)
        # 4 + 8/64 + 32/(64*256) = 4.126953125 bits
        self.assertAlmostEqual(NF4_DQ_BYTES * 8.0, 4.126953125, places=6)
        self.assertLess(NF4_DQ_BYTES, NF4_BYTES)

    def test_double_quant_savings_on_70b(self) -> None:
        m = MODELS["llama3-70b"]
        saved_gib = m.params_b * 1e9 * (NF4_BYTES - NF4_DQ_BYTES) / GIB
        # ~3.06 GiB saved by double quantization on 70.6B parameters.
        self.assertGreater(saved_gib, 3.0)
        self.assertLess(saved_gib, 3.2)

    def test_lora_params_linear_in_rank_and_target_ordering(self) -> None:
        m = MODELS["qwen3-8b"]
        p_qv_16 = lora_trainable_params(m, 16, "attn_qv")
        p_qv_32 = lora_trainable_params(m, 32, "attn_qv")
        p_qkvo_32 = lora_trainable_params(m, 32, "attn_qkv_o")
        p_all_32 = lora_trainable_params(m, 32, "all_linear")
        self.assertEqual(p_qv_32, p_qv_16 * 2)
        self.assertGreater(p_qkvo_32, p_qv_32)
        self.assertGreater(p_all_32, p_qkvo_32)

    def test_invalid_rank_or_target_raises(self) -> None:
        m = MODELS["qwen3-8b"]
        with self.assertRaises(ValueError):
            lora_trainable_params(m, 0, "all_linear")
        with self.assertRaises(ValueError):
            lora_trainable_params(m, 16, "unknown_target")

    def test_qlora_compresses_70b_static_memory_over_20x(self) -> None:
        row = eval_rank_row(MODELS["llama3-70b"], rank=32, target_set="all_linear")
        self.assertGreater(row.full_ft_static_gib, 1000.0)
        self.assertLess(row.qlora_dq_static_gib, 45.0)
        self.assertGreater(row.static_ratio_vs_full, 20.0)

    def test_moe_all_linear_lora_bloat_vs_attention_only(self) -> None:
        moe = MODELS["qwen3.5-35b-a3b"]
        r_attn = eval_rank_row(moe, rank=64, target_set="attn_qkv_o")
        r_all = eval_rank_row(moe, rank=64, target_set="all_linear")
        # 256 experts x 3 projections inflates all_linear LoRA params > 100x over attn-only.
        self.assertGreater(r_all.lora_params_m, r_attn.lora_params_m * 100.0)
        self.assertGreater(r_all.qlora_dq_static_gib, 50.0)

    def test_bf16_lora_faster_than_full_ft_and_qlora(self) -> None:
        rows = {
            r.mode: r
            for r in compare_qlora_overhead(MODELS["qwen3.8-27b"], GPUS["h100-80g"])
        }
        # BF16 LoRA skips base dW GEMM -> faster than Full-FT.
        self.assertLess(rows["bf16_lora"].total_step_ms, rows["full_ft"].total_step_ms)
        # QLoRA pays NF4 dequantization HBM traffic -> slower than BF16 LoRA.
        self.assertGreater(rows["qlora_dq"].total_step_ms, rows["bf16_lora"].total_step_ms)
        self.assertGreater(rows["qlora_dq"].dequant_ms, 0.0)
        self.assertEqual(rows["bf16_lora"].dequant_ms, 0.0)

    def test_full_checkpointing_triggers_3_dequant_passes_vs_2_for_selective(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        st_none = simulate_training_step(m, g, "qlora_dq", checkpoint="none")
        st_sel = simulate_training_step(m, g, "qlora_dq", checkpoint="selective")
        st_full = simulate_training_step(m, g, "qlora_dq", checkpoint="full")
        self.assertEqual(st_none.dequant_passes, 2)
        self.assertEqual(st_sel.dequant_passes, 2)
        self.assertEqual(st_full.dequant_passes, 3)
        self.assertAlmostEqual(st_full.dequant_ms / st_sel.dequant_ms, 1.5, places=5)

    def test_checkpointing_monotonic_activation_memory(self) -> None:
        m = MODELS["qwen3.8-27b"]
        a_none = estimate_activation_and_logits_gib(m, 2, 4096, checkpoint="none")
        a_sel = estimate_activation_and_logits_gib(m, 2, 4096, checkpoint="selective")
        a_full = estimate_activation_and_logits_gib(m, 2, 4096, checkpoint="full")
        self.assertGreater(a_none, a_sel)
        self.assertGreater(a_sel, a_full)

    def test_single_gpu_70b_fits_qlora_on_h100_but_not_bf16_lora(self) -> None:
        entries = {
            (e.gpu_name, e.model_name, e.mode): e
            for e in eval_single_gpu_fit_matrix(seq_len=4096, micro_batch=1, rank=32)
        }
        bf16_h100 = entries[("H100 SXM 80G", "Llama-3-70B", "bf16_lora")]
        qlora_h100 = entries[("H100 SXM 80G", "Llama-3-70B", "qlora_dq")]
        self.assertFalse(bf16_h100.fits)
        self.assertTrue(qlora_h100.fits)

    def test_single_gpu_b200_fits_bf16_lora_70b(self) -> None:
        entries = {
            (e.gpu_name, e.model_name, e.mode): e
            for e in eval_single_gpu_fit_matrix(seq_len=4096, micro_batch=1, rank=32)
        }
        bf16_b200 = entries[("B200 SXM 180G", "Llama-3-70B", "bf16_lora")]
        self.assertTrue(bf16_b200.fits)
        self.assertGreater(bf16_b200.usd_per_m_tok, 0.0)

    def test_qlora_on_the_fly_dequant_avoids_bf16_double_read_and_70b_all7_count(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        fused = simulate_training_step(m, g, "qlora_dq", checkpoint="full", fused_dequant=True)
        unfused = simulate_training_step(m, g, "qlora_dq", checkpoint="full", fused_dequant=False)
        # On-the-fly SRAM/register dequantization reads only NF4+scale (~0.516 B/param),
        # so it is strictly lower traffic than unfused (+2.0 B/param BF16 temp write).
        expected_ratio = (NF4_DQ_BYTES + 2.0) / NF4_DQ_BYTES
        self.assertAlmostEqual(unfused.dequant_ms / fused.dequant_ms, expected_ratio, places=5)
        self.assertLess(fused.dequant_ms, 150.0)

        # Llama-3-70B r=64 across all 7 linear projections (q,k,v,o,gate,up,down) = 828.38M.
        p70_r64 = lora_trainable_params(MODELS["llama3-70b"], 64, "all_linear")
        self.assertEqual(p70_r64, 828_375_040)


if __name__ == "__main__":
    unittest.main()
