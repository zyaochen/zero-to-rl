"""Unit tests for RL-05 reward model and RLVR verifier simulator."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_verifier as sv


class TestRewardVerifier(unittest.TestCase):
    def test_sigmoid_bounds_and_symmetry(self) -> None:
        self.assertAlmostEqual(sv.sigmoid(0.0), 0.5, places=6)
        self.assertAlmostEqual(sv.sigmoid(2.5) + sv.sigmoid(-2.5), 1.0, places=6)
        self.assertGreater(sv.sigmoid(100.0), 0.999999)
        self.assertLess(sv.sigmoid(-100.0), 1e-6)

    def test_bradley_terry_zero_margin_clean(self) -> None:
        pt = sv.bradley_terry_loss(0.0, noise_rate=0.0)
        self.assertAlmostEqual(pt.loss, math.log(2.0), places=6)
        self.assertAlmostEqual(pt.grad_mag, 0.5, places=6)
        self.assertAlmostEqual(pt.win_prob, 0.5, places=6)

    def test_bradley_terry_noise_raises_floor_and_flips_equilibrium(self) -> None:
        clean = sv.bradley_terry_loss(4.0, noise_rate=0.0)
        noisy = sv.bradley_terry_loss(4.0, noise_rate=0.20)
        self.assertGreater(noisy.loss, clean.loss)
        # With 20% noise, optimal finite margin is log((1-0.2)/0.2) = log(4) ~= 1.3863
        opt = sv.bradley_terry_loss(math.log(4.0), noise_rate=0.20)
        self.assertLess(opt.grad_mag, 1e-6)

    def test_bradley_terry_invalid_noise_raises(self) -> None:
        with self.assertRaises(ValueError):
            sv.bradley_terry_loss(1.0, noise_rate=0.6)

    def test_orm_snr_decays_with_sqrt_steps(self) -> None:
        r4 = sv.orm_vs_prm_snr(4)
        r16 = sv.orm_vs_prm_snr(16)
        self.assertAlmostEqual(r4.orm_snr / r16.orm_snr, 2.0, places=6)
        self.assertGreater(r16.snr_gain, r4.snr_gain)
        self.assertGreater(r16.prm_snr, r16.orm_snr)

    def test_goodhart_peak_increases_with_rm_scale(self) -> None:
        d_small, kl_small = sv.peak_goodhart_kl(1.30, 0.65)
        d_large, kl_large = sv.peak_goodhart_kl(1.48, 0.50)
        self.assertGreater(d_large, d_small)
        self.assertGreater(kl_large, kl_small)
        # Derivative at peak is zero: values slightly left/right are <= peak
        peak = sv.goodhart_gold_reward(d_small, 1.30, 0.65)
        self.assertGreater(peak, sv.goodhart_gold_reward(d_small * 0.9, 1.30, 0.65))
        self.assertGreater(peak, sv.goodhart_gold_reward(d_small * 1.1, 1.30, 0.65))

    def test_goodhart_sweep_shows_proxy_collapse_and_rlvr_monotonicity(self) -> None:
        rows = sv.simulate_goodhart_sweep()
        self.assertEqual(len(rows), 9)
        # 1.5B proxy collapses by sqrt(KL) = 6.0 (gold < peak)
        peak_1_5b = max(r.gold_1_5b for r in rows)
        self.assertLess(rows[-1].gold_1_5b, peak_1_5b)
        # RLVR remains monotonically non-decreasing
        rlvr_vals = [r.gold_rlvr for r in rows]
        self.assertEqual(rlvr_vals, sorted(rlvr_vals))

    def test_sandbox_queue_more_workers_reduces_makespan(self) -> None:
        r256 = sv.simulate_sandbox_queue("w256", 4096, 256, 320.0, 0.08, 1800.0, 5.0, 0.02)
        r512 = sv.simulate_sandbox_queue("w512", 4096, 512, 320.0, 0.08, 1800.0, 5.0, 0.02)
        self.assertLess(r512.makespan_s, r256.makespan_s)
        self.assertLess(r512.gpu_bubble_pct, r256.gpu_bubble_pct)

    def test_sandbox_queue_timeout_inflation_increases_bubble(self) -> None:
        low_t = sv.simulate_sandbox_queue("t5", 4096, 256, 320.0, 0.08, 1800.0, 5.0, 0.02)
        high_t = sv.simulate_sandbox_queue("t15", 4096, 256, 320.0, 0.08, 1800.0, 15.0, 0.05)
        self.assertGreater(high_t.makespan_s, low_t.makespan_s)
        self.assertGreater(high_t.p99_ms, low_t.p99_ms)

    def test_sandbox_queue_deterministic_with_seed(self) -> None:
        a = sv.simulate_sandbox_queue("a", 512, 32, 100.0, 0.05, 500.0, 5.0, 0.02, seed=7)
        b = sv.simulate_sandbox_queue("b", 512, 32, 100.0, 0.05, 500.0, 5.0, 0.02, seed=7)
        self.assertAlmostEqual(a.makespan_s, b.makespan_s, places=9)
        self.assertAlmostEqual(a.p99_ms, b.p99_ms, places=9)

    def test_throughput_cost_math_cheaper_than_70b_rm(self) -> None:
        rows = sv.simulate_throughput_cost(target_rps=256.0)
        by_name = {r.verifier_type: r for r in rows}
        rm70 = by_name["GPU RM: Llama-3-70B (H100 TP2)"]
        math_cpu = by_name["CPU RLVR: 数学规则+SymPy (64c节点)"]
        self.assertGreater(rm70.hourly_usd, math_cpu.hourly_usd * 5.0)
        # TP2: 125 replicas x 2 GPUs/replica = 250 GPUs
        self.assertEqual(rm70.replicas, 125)
        self.assertEqual(rm70.units_needed, rm70.replicas * 2)

    def test_cli_runs_all_scenarios(self) -> None:
        self.assertEqual(sv.main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
