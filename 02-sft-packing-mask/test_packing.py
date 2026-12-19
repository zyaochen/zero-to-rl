"""Unit tests for 02-sft-packing-mask/sim_packing.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_packing import (
    build_cu_seqlens,
    eval_attention_mask_costs,
    eval_loss_accumulation_bias,
    eval_padding_strategies,
    evaluate_packing,
    generate_sft_lengths,
    mask_2d_gib,
    pack_bfd,
    pack_ffd,
    pack_sequential_greedy,
)

from common.rl_specs import GPUS, MODELS


class TestSftPackingMask(unittest.TestCase):
    def test_generated_lengths_within_bounds_and_heavy_tailed(self) -> None:
        lens = generate_sft_lengths(n_samples=2000, max_len=8192, seed=42)
        self.assertEqual(len(lens), 2000)
        self.assertGreaterEqual(min(lens), 64)
        self.assertLessEqual(max(lens), 8192)
        # Heavy-tailed: mean > median and max >> mean.
        s = sorted(lens)
        median = s[len(s) // 2]
        mean = sum(s) / len(s)
        self.assertGreater(mean, median)
        self.assertGreater(max(s), mean * 3.0)

    def test_padding_strategies_monotonic_valid_ratio(self) -> None:
        lens = generate_sft_lengths(n_samples=4000, max_len=8192, seed=42)
        stats = eval_padding_strategies(lens, max_len=8192, batch_size=16)
        by_name = {s.strategy: s for s in stats}
        self.assertLess(
            by_name["Static Max-Pad"].valid_ratio_pct,
            by_name["Dynamic Batch-Pad"].valid_ratio_pct,
        )
        self.assertLess(
            by_name["Dynamic Batch-Pad"].valid_ratio_pct,
            by_name["Sorted Bucketing"].valid_ratio_pct,
        )
        self.assertLess(
            by_name["Sorted Bucketing"].valid_ratio_pct,
            by_name["BFD Pack + Varlen"].valid_ratio_pct,
        )
        self.assertGreater(by_name["BFD Pack + Varlen"].valid_ratio_pct, 98.0)

    def test_static_max_pad_wastes_over_80_percent_tokens(self) -> None:
        lens = generate_sft_lengths(n_samples=4000, max_len=8192, seed=42)
        stats = eval_padding_strategies(lens, max_len=8192, batch_size=16)
        self.assertGreater(stats[0].waste_ratio_pct, 80.0)
        self.assertGreater(stats[0].attn_flops_ratio, 20.0)

    def test_all_packers_preserve_exact_samples_and_capacity(self) -> None:
        lens = generate_sft_lengths(n_samples=600, max_len=4096, seed=7)
        for fn in (pack_sequential_greedy, pack_ffd, pack_bfd):
            bins = fn(lens, 4096)
            flat = [x for b in bins for x in b]
            self.assertEqual(sorted(flat), sorted(lens))
            for b in bins:
                self.assertLessEqual(sum(b), 4096)
                self.assertGreater(len(b), 0)

    def test_ffd_and_bfd_beat_sequential_greedy(self) -> None:
        lens = generate_sft_lengths(n_samples=4000, max_len=8192, seed=42)
        seq = evaluate_packing(lens, 8192, "seq", pack_sequential_greedy(lens, 8192))
        ffd = evaluate_packing(lens, 8192, "ffd", pack_ffd(lens, 8192))
        bfd = evaluate_packing(lens, 8192, "bfd", pack_bfd(lens, 8192))
        self.assertGreater(ffd.fill_rate_pct, seq.fill_rate_pct)
        self.assertGreaterEqual(bfd.fill_rate_pct, ffd.fill_rate_pct)
        self.assertLess(bfd.num_bins, seq.num_bins)

    def test_packer_rejects_oversized_sample(self) -> None:
        for fn in (pack_sequential_greedy, pack_ffd, pack_bfd):
            with self.assertRaises(ValueError):
                fn([1024, 5000], 4096)

    def test_cu_seqlens_and_reset_position_ids(self) -> None:
        cu, pos = build_cu_seqlens([3, 2, 4])
        self.assertEqual(cu, [0, 3, 5, 9])
        self.assertEqual(pos, [0, 1, 2, 0, 1, 0, 1, 2, 3])

    def test_2d_mask_memory_scales_quadratically(self) -> None:
        m8k = mask_2d_gib(micro_batch=2, pack_len=8192, dtype_bytes=2)
        m16k = mask_2d_gib(micro_batch=2, pack_len=16384, dtype_bytes=2)
        m32k = mask_2d_gib(micro_batch=2, pack_len=32768, dtype_bytes=2)
        self.assertAlmostEqual(m16k / m8k, 4.0, places=5)
        self.assertAlmostEqual(m32k / m8k, 16.0, places=5)
        # B=2, 32K x 32K BF16 = 4.0 GiB
        self.assertAlmostEqual(m32k, 4.0, places=5)

    def test_varlen_cuts_attention_flops_by_subseq_count(self) -> None:
        rows = eval_attention_mask_costs(
            MODELS["qwen3-8b"], GPUS["h100-80g"], pack_len=8192, subseq_len=1024
        )
        rows_no_ckpt = eval_attention_mask_costs(
            MODELS["qwen3-8b"],
            GPUS["h100-80g"],
            pack_len=8192,
            subseq_len=1024,
            checkpointing=False,
        )
        by_mode = {r.mode: r for r in rows}
        by_mode_no_ckpt = {r.mode: r for r in rows_no_ckpt}
        dense_attn = by_mode["2D Block-Diag (SDPA)"].attn_gflops
        varlen_attn = by_mode["FlashAttn Varlen"].attn_gflops
        # 8 packed 1024-token subsequences -> exact 8x causal attention FLOPs saving.
        self.assertAlmostEqual(dense_attn / varlen_attn, 8.0, places=5)
        # Checkpointing (4x fwd = 8) vs no checkpointing (3x fwd = 6) -> exact 4/3 ratio.
        self.assertAlmostEqual(
            dense_attn / by_mode_no_ckpt["2D Block-Diag (SDPA)"].attn_gflops,
            4.0 / 3.0,
            places=5,
        )
        self.assertLess(
            by_mode["FlashAttn Varlen"].mask_mib,
            by_mode["2D Block-Diag (SDPA)"].mask_mib * 0.001,
        )

    def test_loss_accumulation_bias_overweights_short_microbatch(self) -> None:
        rows, naive_loss, global_loss = eval_loss_accumulation_bias()
        # Shortest MB (128 tok) vs longest MB (2048 tok) differs by 16x per-token weight.
        self.assertAlmostEqual(
            rows[0].naive_weight_per_tok / rows[3].naive_weight_per_tok, 16.0, places=5
        )
        # Global normalization gives identical per-token weight across all micro-batches.
        weights = {round(r.global_weight_per_tok, 12) for r in rows}
        self.assertEqual(len(weights), 1)
        self.assertGreater(naive_loss, global_loss)

    def test_balanced_microbatches_have_zero_loss_bias(self) -> None:
        rows, naive_loss, global_loss = eval_loss_accumulation_bias(
            [(1024, 1.8), (1024, 1.4), (1024, 1.6), (1024, 1.2)]
        )
        self.assertAlmostEqual(naive_loss, global_loss, places=6)
        for r in rows:
            self.assertAlmostEqual(r.weight_ratio, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
