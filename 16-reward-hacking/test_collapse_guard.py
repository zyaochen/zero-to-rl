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

    def test_k3_has_lower_error_than_k1(self) -> None:
        rows = simulate_kl_controllers()
        k1_bias = rows[0].kl_est_bias
        k3_bias = rows[3].kl_est_bias
        self.assertLess(k3_bias, k1_bias)

    def test_clip_higher_extends_entropy_half_life(self) -> None:
        rows = simulate_entropy_and_length()
        std = rows[0]
        clip_soft = rows[-1]
        self.assertGreater(clip_soft.entropy_half_life_steps, std.entropy_half_life_steps * 2)
        self.assertLess(clip_soft.trunc_ratio_pct, std.trunc_ratio_pct)
        self.assertGreater(clip_soft.pass8_pct, std.pass8_pct)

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
