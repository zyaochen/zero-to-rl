"""Unit tests for 04-dpo-preference/sim_dpo.py."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_dpo import (
    eval_gradient_dynamics,
    eval_length_bias,
    eval_noisy_label_robustness,
    eval_ref_memory_strategies,
    log_sigmoid,
    sigmoid,
    simulate_likelihood_displacement,
)

from common.rl_specs import GPUS, MODELS


class TestDpoPreference(unittest.TestCase):
    def test_sigmoid_and_log_sigmoid_stability(self) -> None:
        self.assertAlmostEqual(sigmoid(0.0), 0.5, places=6)
        self.assertAlmostEqual(log_sigmoid(0.0), -math.log(2.0), places=6)
        # Extreme values should not overflow or underflow to NaN.
        self.assertAlmostEqual(sigmoid(100.0), 1.0, places=6)
        self.assertAlmostEqual(sigmoid(-100.0), 0.0, places=6)
        self.assertAlmostEqual(log_sigmoid(-100.0), -100.0, places=6)

    def test_dpo_push_always_positive_while_ipo_reverses_past_target(self) -> None:
        pts = {p.margin_h: p for p in eval_gradient_dynamics()}
        # DPO gradient push is strictly positive even at h=+10.
        for pt in pts.values():
            self.assertGreater(pt.dpo_push, 0.0)
        # IPO target at tau=0.1 is 1/(2*0.1) = 5.0: push=0 at 5.0, negative past 5.0.
        self.assertAlmostEqual(pts[5.0].ipo_push, 0.0, places=6)
        self.assertAlmostEqual(pts[5.0].ipo_loss, 0.0, places=6)
        self.assertGreater(pts[2.0].ipo_push, 0.0)
        self.assertLess(pts[8.0].ipo_push, 0.0)
        self.assertLess(pts[10.0].ipo_push, pts[8.0].ipo_push)

    def test_likelihood_displacement_occurs_in_dpo_and_fixed_by_nll(self) -> None:
        res = {r.method: r for r in simulate_likelihood_displacement()}
        # Standard DPO increases margin while pulling chosen logp downward.
        self.assertLess(res["DPO"].delta_logp_w, 0.0)
        self.assertGreater(res["DPO"].final_margin, 0.15)
        # Adding NLL anchor keeps chosen logp from collapsing and stays physically <= 0.
        self.assertGreater(res["DPO+NLL"].delta_logp_w, 0.0)
        self.assertLess(res["DPO+NLL"].final_logp_w, 0.0)
        self.assertGreater(res["DPO+NLL"].final_logp_w, res["DPO"].final_logp_w)

    def test_length_bias_flips_dpo_sign_while_simpo_stays_invariant(self) -> None:
        rows = {r.ratio_w_over_l: r for r in eval_length_bias()}
        # Equal length: chosen has higher per-token quality (-1.10 > -1.25) -> positive diff.
        self.assertFalse(rows[1.0].dpo_wrong_sign)
        self.assertGreater(rows[1.0].dpo_raw_diff, 0.0)
        # 2x longer chosen flips summed logp diff negative despite higher per-token quality!
        self.assertTrue(rows[2.0].dpo_wrong_sign)
        self.assertLess(rows[2.0].dpo_raw_diff, 0.0)
        # SimPO average logp diff is strictly invariant across all length ratios.
        avg_diffs = {round(r.simpo_avg_diff, 6) for r in rows.values()}
        self.assertEqual(len(avg_diffs), 1)
        self.assertAlmostEqual(next(iter(avg_diffs)), 0.15, places=6)

    def test_unsharded_ref_ooms_on_27b_h100_while_zero3_and_simpo_fit(self) -> None:
        rows = {
            r.strategy: r
            for r in eval_ref_memory_strategies(
                MODELS["qwen3.8-27b"], GPUS["h100-80g"], world_size=8
            )
        }
        self.assertFalse(rows["Online Ref (Unsharded)"].fits)
        self.assertTrue(rows["Online Ref (ZeRO-3)"].fits)
        self.assertTrue(rows["LoRA disable_adapter"].fits)
        self.assertTrue(rows["Precompute / SimPO"].fits)

    def test_precompute_and_simpo_eliminate_ref_memory_and_ref_forward(self) -> None:
        rows = {
            r.strategy: r
            for r in eval_ref_memory_strategies(
                MODELS["qwen3.8-27b"], GPUS["h100-80g"], world_size=8
            )
        }
        z3 = rows["Online Ref (ZeRO-3)"]
        simpo = rows["Precompute / SimPO"]
        self.assertEqual(simpo.ref_static_gib, 0.0)
        self.assertEqual(simpo.ref_fwd_s, 0.0)
        self.assertLess(simpo.total_s, z3.total_s)
        self.assertLess(simpo.usd_per_100k_pairs, z3.usd_per_100k_pairs)

    def test_lora_disable_adapter_has_zero_ref_memory_and_fastest_step(self) -> None:
        rows = {
            r.strategy: r
            for r in eval_ref_memory_strategies(
                MODELS["llama3-70b"], GPUS["h200-141g"], world_size=8
            )
        }
        lora = rows["LoRA disable_adapter"]
        z3 = rows["Online Ref (ZeRO-3)"]
        self.assertEqual(lora.ref_static_gib, 0.0)
        self.assertGreater(lora.ref_fwd_s, 0.0)
        self.assertLess(lora.total_gib, z3.total_gib)
        self.assertLess(lora.total_s, z3.total_s)

    def test_zero_noise_causes_dpo_kl_drift_while_ipo_stays_bounded(self) -> None:
        rows = {
            (r.noise_pct, r.method): r for r in eval_noisy_label_robustness()
        }
        dpo0 = rows[(0.0, "DPO")]
        ipo0 = rows[(0.0, "IPO")]
        self.assertTrue(dpo0.overfit_flag)
        self.assertFalse(ipo0.overfit_flag)
        # IPO exact fixed point at p=0, tau=0.1 is 5.0.
        self.assertAlmostEqual(ipo0.final_margin, 5.0, places=2)
        self.assertGreater(dpo0.kl_proxy, ipo0.kl_proxy * 5.0)

    def test_ipo_fixed_point_shrinks_linearly_with_noise(self) -> None:
        rows = {
            (r.noise_pct, r.method): r for r in eval_noisy_label_robustness()
        }
        # Exact theoretical fixed point: (1 - 2p) / (2 * 0.1) = 5 * (1 - 2p).
        self.assertAlmostEqual(rows[(0.0, "IPO")].final_margin, 5.0, places=2)
        self.assertAlmostEqual(rows[(10.0, "IPO")].final_margin, 4.0, places=2)
        self.assertAlmostEqual(rows[(20.0, "IPO")].final_margin, 3.0, places=2)

    def test_noise_reduces_final_margin_for_all_methods(self) -> None:
        rows = {
            (r.noise_pct, r.method): r for r in eval_noisy_label_robustness()
        }
        for method in ("DPO", "IPO", "SimPO"):
            self.assertGreater(
                rows[(0.0, method)].final_margin,
                rows[(20.0, method)].final_margin,
            )


if __name__ == "__main__":
    unittest.main()
