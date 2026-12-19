"""Unit tests for 01-posttrain-ledger/sim_ledger.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_ledger import (
    ROLES,
    activation_memory_gib,
    compute_memory_ledger,
    compute_step_time,
    logits_peak_gib,
    minimum_gpus_to_fit,
)

from common.rl_specs import GIB, GPUS, MODELS


class TestPosttrainLedger(unittest.TestCase):
    def test_role_static_bytes_ratios(self) -> None:
        # Unsharded static bytes per param: SFT=16, DPO=18, GRPO=18, PPO=36.
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        sft = compute_memory_ledger(m, g, "sft", world_size=1, zero_stage=0)
        dpo = compute_memory_ledger(m, g, "dpo", world_size=1, zero_stage=0)
        grpo = compute_memory_ledger(m, g, "grpo", world_size=1, zero_stage=0)
        ppo = compute_memory_ledger(m, g, "ppo", world_size=1, zero_stage=0)

        self.assertAlmostEqual(
            sft.trainable_static_gib + sft.frozen_static_gib,
            m.params_b * 1e9 * 16.0 / GIB,
            places=5,
        )
        self.assertAlmostEqual(
            dpo.trainable_static_gib + dpo.frozen_static_gib,
            m.params_b * 1e9 * 18.0 / GIB,
            places=5,
        )
        self.assertAlmostEqual(
            grpo.trainable_static_gib + grpo.frozen_static_gib,
            dpo.trainable_static_gib + dpo.frozen_static_gib,
            places=5,
        )
        self.assertAlmostEqual(
            ppo.trainable_static_gib + ppo.frozen_static_gib,
            m.params_b * 1e9 * 36.0 / GIB,
            places=5,
        )

    def test_ppo_exceeds_grpo_static_memory_by_2x(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        grpo = compute_memory_ledger(m, g, "grpo", world_size=8, zero_stage=3)
        ppo = compute_memory_ledger(m, g, "ppo", world_size=8, zero_stage=3)
        self.assertAlmostEqual(
            (ppo.trainable_static_gib + ppo.frozen_static_gib)
            / (grpo.trainable_static_gib + grpo.frozen_static_gib),
            2.0,
            places=5,
        )

    def test_zero3_scales_static_memory_linearly(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h200-141g"]
        m8 = compute_memory_ledger(m, g, "ppo", world_size=8, zero_stage=3)
        m16 = compute_memory_ledger(m, g, "ppo", world_size=16, zero_stage=3)
        self.assertAlmostEqual(m8.trainable_static_gib / m16.trainable_static_gib, 2.0, places=5)
        self.assertAlmostEqual(m8.frozen_static_gib / m16.frozen_static_gib, 2.0, places=5)

    def test_large_vocab_logits_spike_and_chunking(self) -> None:
        m = MODELS["qwen3.8-27b"]
        raw = logits_peak_gib(m, micro_batch=2, seq_len=2048, fp32_logits=True)
        # 2 * 2048 * 248320 * 8 / 1024**3 = 7.5604 GiB
        self.assertGreater(raw, 7.5)
        self.assertLess(raw, 7.6)

        g = GPUS["h100-80g"]
        full_mem = compute_memory_ledger(
            m, g, "dpo", world_size=8, zero_stage=3, chunked_logits=False
        )
        chunk_mem = compute_memory_ledger(
            m, g, "dpo", world_size=8, zero_stage=3, chunked_logits=True
        )
        self.assertGreater(full_mem.logits_peak_gib, chunk_mem.logits_peak_gib * 7.5)

    def test_checkpointing_reduces_activation_memory(self) -> None:
        m = MODELS["qwen3-8b"]
        act_no_ckpt = activation_memory_gib(m, 2, 2048, checkpointing=False)
        act_ckpt = activation_memory_gib(m, 2, 2048, checkpointing=True)
        self.assertGreater(act_no_ckpt, act_ckpt * 5.0)

    def test_sft_and_dpo_have_zero_rollout_and_sync_time(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        for p in ("sft", "dpo"):
            st = compute_step_time(m, g, p, world_size=8)
            self.assertEqual(st.rollout_prefill_s, 0.0)
            self.assertEqual(st.rollout_decode_s, 0.0)
            self.assertEqual(st.weight_sync_s, 0.0)
            self.assertEqual(st.rollout_share_pct, 0.0)

    def test_dpo_has_ref_forward_and_double_tokens_over_sft(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        sft = compute_step_time(m, g, "sft", world_size=8, prompts_per_step=64)
        dpo = compute_step_time(m, g, "dpo", world_size=8, prompts_per_step=64)
        self.assertEqual(sft.ref_logprob_s, 0.0)
        self.assertGreater(dpo.ref_logprob_s, 0.0)
        self.assertEqual(dpo.train_tokens_per_step, sft.train_tokens_per_step * 2)
        self.assertGreater(dpo.total_s, sft.total_s * 2.0)

    def test_grpo_rollout_dominates_step_time(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        st = compute_step_time(
            m, g, "grpo", world_size=8, prompts_per_step=64, group_size=8
        )
        self.assertGreater(st.rollout_share_pct, 50.0)
        self.assertGreater(st.rollout_decode_s, st.rollout_prefill_s * 10.0)

    def test_grpo_group_size_monotonic_total_time(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        t4 = compute_step_time(m, g, "grpo", world_size=8, group_size=4)
        t8 = compute_step_time(m, g, "grpo", world_size=8, group_size=8)
        t16 = compute_step_time(m, g, "grpo", world_size=8, group_size=16)
        self.assertLess(t4.total_s, t8.total_s)
        self.assertLess(t8.total_s, t16.total_s)
        self.assertEqual(t16.train_tokens_per_step, t8.train_tokens_per_step * 2)

    def test_moe_active_compute_vs_total_static_memory(self) -> None:
        moe = MODELS["qwen3.5-35b-a3b"]
        dense = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        # MoE has more total params (35B > 27B) -> larger static state & sync time.
        m_moe = compute_memory_ledger(moe, g, "grpo", world_size=8, zero_stage=3)
        m_dense = compute_memory_ledger(dense, g, "grpo", world_size=8, zero_stage=3)
        self.assertGreater(m_moe.trainable_static_gib, m_dense.trainable_static_gib)

        # MoE has far smaller active params (3B < 27B) -> much faster train FLOPs.
        s_moe = compute_step_time(moe, g, "grpo", world_size=8, group_size=8)
        s_dense = compute_step_time(dense, g, "grpo", world_size=8, group_size=8)
        self.assertGreater(s_moe.weight_sync_s, s_dense.weight_sync_s)
        self.assertLess(s_moe.train_step_s, s_dense.train_step_s * 0.2)

    def test_minimum_gpus_to_fit_increases_with_model_and_paradigm(self) -> None:
        g = GPUS["h100-80g"]
        n_8b_sft = minimum_gpus_to_fit(MODELS["qwen3-8b"], g, "sft")
        n_27b_ppo = minimum_gpus_to_fit(MODELS["qwen3.8-27b"], g, "ppo")
        n_70b_ppo = minimum_gpus_to_fit(MODELS["llama3-70b"], g, "ppo")
        self.assertLessEqual(n_8b_sft, n_27b_ppo)
        self.assertLess(n_27b_ppo, n_70b_ppo)

    def test_higher_hbm_gpu_needs_no_more_gpus(self) -> None:
        m = MODELS["llama3-70b"]
        n_h100 = minimum_gpus_to_fit(m, GPUS["h100-80g"], "grpo")
        n_b200 = minimum_gpus_to_fit(m, GPUS["b200-180g"], "grpo")
        self.assertGreaterEqual(n_h100, n_b200)
        self.assertEqual(len(ROLES), 4)


if __name__ == "__main__":
    unittest.main()
