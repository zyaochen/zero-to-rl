"""Unit tests for RL-06 PPO clipping, GAE, KL estimators, and memory ledger."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_ppo as sp


class TestPpoClipGae(unittest.TestCase):
    def test_ppo_surrogate_clips_positive_advantage_above_upper(self) -> None:
        pt = sp.ppo_surrogate(1.35, 1.0, eps=0.2)
        self.assertAlmostEqual(pt.objective, 1.2, places=6)
        self.assertFalse(pt.grad_active)

    def test_ppo_surrogate_does_not_clip_positive_advantage_below_lower(self) -> None:
        pt = sp.ppo_surrogate(0.65, 1.0, eps=0.2)
        self.assertAlmostEqual(pt.objective, 0.65, places=6)
        self.assertTrue(pt.grad_active)

    def test_ppo_surrogate_clips_negative_advantage_below_lower(self) -> None:
        pt = sp.ppo_surrogate(0.65, -1.0, eps=0.2)
        self.assertAlmostEqual(pt.objective, -0.8, places=6)
        self.assertFalse(pt.grad_active)

    def test_ppo_surrogate_does_not_clip_negative_advantage_above_upper(self) -> None:
        pt = sp.ppo_surrogate(1.40, -1.0, eps=0.2)
        self.assertAlmostEqual(pt.objective, -1.40, places=6)
        self.assertTrue(pt.grad_active)

    def test_epoch_drift_increases_clip_fraction_monotonically(self) -> None:
        rows = sp.simulate_epoch_drift()
        clips = [r.clip_fraction for r in rows]
        kls = [r.approx_kl for r in rows]
        self.assertEqual(clips, sorted(clips))
        self.assertEqual(kls, sorted(kls))
        self.assertGreater(clips[-1], clips[0])

    def test_compute_gae_lambda_zero_equals_one_step_td(self) -> None:
        rewards = [0.0, 0.0, 1.0]
        values = [0.2, 0.5, 0.8]
        adv = sp.compute_gae(rewards, values, gamma=1.0, lam=0.0, last_value=0.0)
        self.assertAlmostEqual(adv[0], 0.3, places=6)
        self.assertAlmostEqual(adv[1], 0.3, places=6)
        self.assertAlmostEqual(adv[2], 0.2, places=6)

    def test_compute_gae_lambda_one_equals_monte_carlo(self) -> None:
        rewards = [0.0, 0.0, 1.0]
        values = [0.2, 0.5, 0.8]
        adv = sp.compute_gae(rewards, values, gamma=1.0, lam=1.0, last_value=0.0)
        self.assertAlmostEqual(adv[0], 0.8, places=6)
        self.assertAlmostEqual(adv[1], 0.5, places=6)
        self.assertAlmostEqual(adv[2], 0.2, places=6)

    def test_gae_discount_099_vanishes_at_horizon_512(self) -> None:
        rows = sp.simulate_gae_tradeoff(horizon=512)
        by_key = {(r.gamma, r.lam): r for r in rows}
        self.assertLess(by_key[(0.99, 0.95)].early_credit_weight, 1e-6)
        self.assertEqual(by_key[(1.00, 1.00)].early_credit_weight, 1.0)

    def test_kl_k3_unbiased_and_lower_variance_than_k1(self) -> None:
        rows = sp.simulate_kl_estimators(sigmas=(0.25, 0.50), samples=12000, seed=7)
        for r in rows:
            self.assertAlmostEqual(r.k3_mean, r.true_kl, delta=0.015)
            self.assertLess(r.k3_std, r.k1_std)

    def test_critic_warmup_preserves_higher_ev_and_entropy(self) -> None:
        rows = sp.simulate_critic_warmup()
        step20 = next(r for r in rows if r.step == 20)
        step120 = next(r for r in rows if r.step == 120)
        self.assertGreater(step20.ev_warmup_20, step20.ev_no_warmup)
        self.assertGreater(step120.entropy_warmup_20, step120.entropy_no_warmup)

    def test_ppo_4model_uses_double_grpo_2model_memory(self) -> None:
        rows = sp.simulate_ppo_memory_ledger()
        for r in rows:
            self.assertAlmostEqual(r.ppo_4model_gib / r.grpo_2model_gib, 2.0, places=5)
            self.assertLess(r.ppo_rlvr_3model_gib, r.ppo_4model_gib)
            self.assertGreater(r.ppo_rlvr_3model_gib, r.grpo_2model_gib)

    def test_cli_runs_all_scenarios(self) -> None:
        self.assertEqual(sp.main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
