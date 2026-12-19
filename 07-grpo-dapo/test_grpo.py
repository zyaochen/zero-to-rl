"""Unit tests for RL-07 GRPO, Dr.GRPO, and DAPO simulator."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_grpo as sg


class TestGrpoDapo(unittest.TestCase):
    def test_zero_grad_prob_exact_formula(self) -> None:
        # p=0.5, G=4 -> 2 * (0.5)^4 = 0.125
        self.assertAlmostEqual(sg.group_zero_grad_prob(0.5, 4), 0.125, places=6)
        # p=0.95, G=8 -> 0.95^8 + 0.05^8
        expected = 0.95**8 + 0.05**8
        self.assertAlmostEqual(sg.group_zero_grad_prob(0.95, 8), expected, places=9)

    def test_zero_grad_prob_decreases_with_group_size(self) -> None:
        p4 = sg.group_zero_grad_prob(0.20, 4)
        p8 = sg.group_zero_grad_prob(0.20, 8)
        p16 = sg.group_zero_grad_prob(0.20, 16)
        self.assertGreater(p4, p8)
        self.assertGreater(p8, p16)

    def test_invalid_group_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            sg.group_zero_grad_prob(1.2, 8)
        with self.assertRaises(ValueError):
            sg.group_zero_grad_prob(0.5, 1)

    def test_grpo_length_bias_ratio_is_8x_while_dr_grpo_and_dapo_are_invariant(self) -> None:
        w_g_short, w_dr_short, w_da_short = sg.compute_token_weights(0.50, 512, 1.0)
        w_g_long, w_dr_long, w_da_long = sg.compute_token_weights(0.50, 4096, 1.0)
        self.assertAlmostEqual(w_g_short / w_g_long, 8.0, places=5)
        self.assertAlmostEqual(w_dr_short, w_dr_long, places=6)
        self.assertAlmostEqual(w_da_short, w_da_long, places=6)

    def test_grpo_wrong_long_underpenalized_8x(self) -> None:
        w_g_short_err, _, _ = sg.compute_token_weights(0.50, 512, 0.0)
        w_g_long_err, _, _ = sg.compute_token_weights(0.50, 4096, 0.0)
        self.assertLess(w_g_short_err, 0.0)
        self.assertLess(w_g_long_err, 0.0)
        self.assertAlmostEqual(abs(w_g_short_err) / abs(w_g_long_err), 8.0, places=5)

    def test_difficulty_bias_std_normalization_upweights_extreme_prompts(self) -> None:
        # At p=0.1, std = sqrt(0.09) = 0.3; at p=0.5, std = 0.5
        # Correct reward advantage: (1-0.1)/0.3 = 3.0 vs (1-0.5)/0.5 = 1.0 -> 3x ratio
        w_g_hard, w_dr_hard, _ = sg.compute_token_weights(0.10, 512, 1.0)
        w_g_mid, w_dr_mid, _ = sg.compute_token_weights(0.50, 512, 1.0)
        self.assertAlmostEqual(w_g_hard / w_g_mid, 3.0, places=3)
        # Dr.GRPO removes std division: (1-0.1)/(1-0.5) = 1.8x (proportional to surprise, not 1/std)
        self.assertAlmostEqual(w_dr_hard / w_dr_mid, 1.8, places=5)

    def test_clip_higher_relaxes_upper_bound_and_lowers_clip_rate(self) -> None:
        rows, curve = sg.simulate_clip_higher()
        for r in rows:
            self.assertGreaterEqual(r.higher_max_prob, r.sym_max_prob)
            self.assertLessEqual(r.clip_rate_higher_pct, r.clip_rate_sym_pct)
        # At step 200, Clip-Higher sustains higher entropy and Pass@1
        self.assertGreater(curve[-1].entropy_higher, curve[-1].entropy_sym)
        self.assertGreater(curve[-1].pass1_higher, curve[-1].pass1_sym)

    def test_soft_overlong_penalty_piecewise_linear(self) -> None:
        self.assertEqual(sg.soft_overlong_penalty(4096, 8192, 2048), 0.0)
        self.assertEqual(sg.soft_overlong_penalty(6144, 8192, 2048), 0.0)
        self.assertAlmostEqual(sg.soft_overlong_penalty(7168, 8192, 2048), -0.5, places=6)
        self.assertEqual(sg.soft_overlong_penalty(8192, 8192, 2048), -1.0)
        self.assertEqual(sg.soft_overlong_penalty(9000, 8192, 2048), -1.0)

    def test_dynamic_sampling_eliminates_zero_grad_at_known_oversampling_cost(self) -> None:
        rows = sg.simulate_dynamic_sampling(target_eff=512, group_size=16)
        by_name = {r.strategy: r for r in rows}
        static16 = by_name["静态 GRPO (G=16, 无过滤)"]
        dapo16 = by_name["DAPO 动态采样 (G=16, 过采样补齐)"]
        self.assertGreater(static16.zero_grad_pct, 20.0)
        self.assertEqual(dapo16.zero_grad_pct, 0.0)
        self.assertEqual(dapo16.target_eff_prompts, 512)
        self.assertGreater(dapo16.rollout_overhead_x, 1.2)
        self.assertAlmostEqual(
            dapo16.grad_snr_gain_x,
            math.sqrt(512 / static16.target_eff_prompts),
            places=5,
        )

    def test_dynamic_sampling_g8_has_higher_overhead_than_g16(self) -> None:
        rows = sg.simulate_dynamic_sampling(target_eff=512, group_size=16)
        dapo8 = next(r for r in rows if "G=8" in r.strategy and "DAPO" in r.strategy)
        dapo16 = next(r for r in rows if "G=16" in r.strategy and "DAPO" in r.strategy)
        self.assertGreater(dapo8.rollout_overhead_x, dapo16.rollout_overhead_x)

    def test_cli_runs_all_scenarios(self) -> None:
        self.assertEqual(sg.main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
