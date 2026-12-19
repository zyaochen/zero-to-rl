"""Unit tests for common/rl_specs.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rl_specs import GIB, GPUS, MODELS, adamw_state_bytes_per_param


class TestRlSpecs(unittest.TestCase):
    def test_models_and_gpus_present(self) -> None:
        self.assertGreaterEqual(len(MODELS), 5)
        self.assertGreaterEqual(len(GPUS), 4)
        for m in MODELS.values():
            self.assertGreater(m.params_b, 0)
            self.assertLessEqual(m.active_params_b, m.params_b)
            self.assertGreater(m.kv_bytes_per_token(), 0)

    def test_qwen3_8b_kv_and_weight(self) -> None:
        m = MODELS["qwen3-8b"]
        # 2 * 36 * 8 * 128 * 2 = 147,456 B/token = 144 KiB/token
        self.assertEqual(m.kv_bytes_per_token(2.0), 147456.0)
        self.assertAlmostEqual(m.weight_gib(2.0), 8.19e9 * 2 / GIB, places=6)

    def test_deepseek_v3_mla_kv(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        # MLA: 61 layers * (512 latent + 64 RoPE) * 2 B = 70,272 B/token = 68.625 KiB/token
        self.assertEqual(m.kv_latent_dim, 576)
        self.assertEqual(m.kv_bytes_per_token(2.0), 70272.0)
        self.assertLess(m.kv_bytes_per_token(2.0), MODELS["qwen3-8b"].kv_bytes_per_token(2.0))

    def test_adamw_zero_stages_monotonic(self) -> None:
        s0 = adamw_state_bytes_per_param(0, 8)
        s1 = adamw_state_bytes_per_param(1, 8)
        s2 = adamw_state_bytes_per_param(2, 8)
        s3 = adamw_state_bytes_per_param(3, 8)
        self.assertEqual(s0, 16.0)
        self.assertEqual(s3, 2.0)
        self.assertGreater(s0, s1)
        self.assertGreater(s1, s2)
        self.assertGreater(s2, s3)

    def test_moe_active_flops_smaller_than_dense_total(self) -> None:
        moe = MODELS["qwen3.5-35b-a3b"]
        dense = MODELS["qwen3.8-27b"]
        self.assertTrue(moe.is_moe)
        self.assertLess(moe.training_flops_per_token(), dense.training_flops_per_token())


if __name__ == "__main__":
    unittest.main()
