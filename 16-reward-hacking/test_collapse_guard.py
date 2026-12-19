"""Unit tests for RL-16 reward hacking and collapse guard simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_collapse_guard import (
    benchmark_kl_estimators,
    evaluate_guard_state_machine,
    kl_k1_vs_k3,
    simulate_collapse_modes,
    simulate_entropy_and_length,
    simulate_kl_controllers,
)


class TestCollapseGuard(unittest.TestCase):
    def test_modes_count_and_healthy_wins(self) -> None:
        rows = simulate_collapse_modes()
        self.assertEqual(len(rows), 5)
        healthy = rows[0]
        self.assertEqual(healthy.collapse_step, -1)
        for bad in rows[1:]:
            self.assertGreater(bad.collapse_step, 0)
            self.assertGreater(healthy.true_eval_s200, bad.true_eval_s200)

    def test_length_explosion_exceeds_5000(self) -> None:
        rows = simulate_collapse_modes()
        by_mode = {r.mode: r for r in rows}
        self.assertGreater(by_mode["Length Explosion"].mean_len_s200, 5000)

    def test_format_hack_largest_proxy_true_gap(self) -> None:
        rows = simulate_collapse_modes()
        by_mode = {r.mode: r for r in rows}
        self.assertGreater(by_mode["Format Reward Hack"].proxy_true_gap, 0.40)

    def test_entropy_collapse_drops_below_01(self) -> None:
        rows = simulate_collapse_modes()
        by_mode = {r.mode: r for r in rows}
        self.assertLess(by_mode["Entropy Collapse"].entropy_s200, 0.10)

    def test_k3_non_negative(self) -> None:
        k1, k3 = kl_k1_vs_k3([-0.4, -0.1, 0.0, 0.2, 0.5])
        self.assertGreaterEqual(k3, 0.0)
        self.assertIsInstance(k1, float)

    def test_kl_controllers_dapo_and_pid_top_eval(self) -> None:
        rows = simulate_kl_controllers()
        self.assertEqual(len(rows), 5)
        by_ctrl = {r.controller: r for r in rows}
        self.assertGreater(
            by_ctrl["DAPO Clip-Higher + k3"].final_true_eval,
            by_ctrl["No KL Penalty (beta=0)"].final_true_eval,
        )
        self.assertLess(
            by_ctrl["Adaptive KL PID (target=0.04)"].proxy_gap,
            by_ctrl["No KL Penalty (beta=0)"].proxy_gap,
        )

    def test_k1_and_k3_both_unbiased_while_k3_has_much_lower_rmse_and_zero_negatives(self) -> None:
        mc = benchmark_kl_estimators(sigma=0.30, batch_tokens=256, n_trials=400, seed=16)
        # Both k1 and k3 are unbiased estimators of true_kl = 0.045
        self.assertAlmostEqual(mc["k1_mean"], mc["true_kl"], delta=0.004)
        self.assertAlmostEqual(mc["k3_mean"], mc["true_kl"], delta=0.002)
        # k3 cuts Monte Carlo RMSE by >3x and eliminates negative single-token estimates
        self.assertLess(mc["k3_rmse"], mc["k1_rmse"] / 3.0)
        self.assertGreater(mc["k1_neg_pct"], 35.0)
        self.assertEqual(mc["k3_neg_pct"], 0.0)

    def test_kl_pid_tracks_target_kl_dynamically(self) -> None:
        low_target = simulate_kl_controllers(steps=200, target_kl=0.025, seed=16)
        high_target = simulate_kl_controllers(steps=200, target_kl=0.060, seed=16)
        pid_low = next(r for r in low_target if "PID" in r.controller)
        pid_high = next(r for r in high_target if "PID" in r.controller)
        self.assertLess(pid_low.mean_kl, pid_high.mean_kl)
        # Fixed beta monotonically suppresses KL as beta increases: beta=0 > 0.005 > 0.10
        by_ctrl = {r.controller: r for r in low_target}
        self.assertGreater(
            by_ctrl["No KL Penalty (beta=0)"].mean_kl,
            by_ctrl["Fixed Low Beta (beta=0.005)"].mean_kl,
        )
        self.assertGreater(
            by_ctrl["Fixed Low Beta (beta=0.005)"].mean_kl,
            by_ctrl["Fixed High Beta (beta=0.10)"].mean_kl,
        )

    def test_clip_higher_extends_entropy_half_life_and_soft_buffer_cuts_truncation(self) -> None:
        rows = simulate_entropy_and_length(steps=300, seed=29)
        std, hard, ch, clip_soft = rows
        self.assertGreater(ch.entropy_half_life_steps, std.entropy_half_life_steps * 2)
        self.assertGreater(clip_soft.entropy_half_life_steps, ch.entropy_half_life_steps)
        self.assertGreater(hard.trunc_ratio_pct, std.trunc_ratio_pct)
        self.assertLess(clip_soft.trunc_ratio_pct, std.trunc_ratio_pct * 0.25)
        self.assertGreater(clip_soft.pass1_pct, std.pass1_pct)
        self.assertGreater(clip_soft.pass8_pct, std.pass8_pct)
        # Longer horizon causes further entropy decay
        short_run = simulate_entropy_and_length(steps=120, seed=29)
        self.assertGreater(short_run[0].entropy_at_s300, std.entropy_at_s300)

    def test_guard_composite_zero_false_alarms(self) -> None:
        rows = evaluate_guard_state_machine()
        self.assertEqual(len(rows), 4)
        single_kl = rows[1]
        composite = rows[3]
        self.assertGreater(single_kl.false_alarms, 0)
        self.assertEqual(composite.false_alarms, 0)

    def test_guard_composite_catches_before_irreversible(self) -> None:
        rows = evaluate_guard_state_machine()
        composite = rows[3]
        self.assertGreater(composite.lead_time_steps, 0)
        self.assertGreater(composite.saved_gpu_hours_128h100, 500.0)
        self.assertGreater(composite.saved_usd, 1500.0)

    def test_guard_reproducible(self) -> None:
        self.assertEqual(evaluate_guard_state_machine(), evaluate_guard_state_machine())

    def test_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_collapse_guard.py"), "--scenario", "all"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
