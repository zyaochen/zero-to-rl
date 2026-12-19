"""Unit tests for RL-15 multi-turn credit assignment simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_multiturn_credit import (
    simulate_gae_and_norm,
    simulate_loss_masking,
    simulate_prm_vs_orm,
    simulate_tree_sampling,
)


class TestMultiturnCredit(unittest.TestCase):
    def test_masking_strict_highest_snr(self) -> None:
        rows = simulate_loss_masking()
        self.assertEqual(len(rows), 3)
        self.assertGreater(rows[2].grad_snr, rows[1].grad_snr)
        self.assertGreater(rows[2].grad_snr, rows[0].grad_snr)

    def test_masking_reduces_kl_drift(self) -> None:
        rows = simulate_loss_masking()
        self.assertLess(rows[2].kl_drift_per_100_steps, rows[0].kl_drift_per_100_steps)
        self.assertGreater(rows[2].eval_pass1_pct, rows[0].eval_pass1_pct)

    def test_masking_token_accounting(self) -> None:
        rows = simulate_loss_masking(turns=6, prompt_tokens=512, assistant_tok_per_turn=240, env_tok_per_turn=680)
        self.assertEqual(rows[0].total_tokens, 6032)
        self.assertEqual(rows[2].assistant_tokens, 1440)
        self.assertAlmostEqual(rows[2].trained_ratio_pct, 1440 / 6032 * 100.0, places=2)

    def test_tree_sampling_kv_savings(self) -> None:
        rows = simulate_tree_sampling()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0].kv_saving_pct, 0.0)
        for r in rows[1:]:
            self.assertGreater(r.kv_saving_pct, 20.0)
            self.assertLess(r.kv_gib_qwen8b, rows[0].kv_gib_qwen8b)

    def test_tree_sampling_reduces_turn2_variance(self) -> None:
        rows = simulate_tree_sampling()
        flat = rows[0]
        critical = rows[3]
        self.assertLess(critical.adv_var_turn2, flat.adv_var_turn2)
        self.assertGreater(critical.fork_accuracy_pct, flat.fork_accuracy_pct)

    def test_tree_sampling_reproducible(self) -> None:
        self.assertEqual(simulate_tree_sampling(seed=99), simulate_tree_sampling(seed=99))

    def test_prm_hybrid_best_f1(self) -> None:
        rows = simulate_prm_vs_orm()
        self.assertEqual(len(rows), 5)
        hybrid = rows[-1]
        for other in rows[:-1]:
            self.assertGreater(hybrid.credit_f1, other.credit_f1)
            self.assertGreater(hybrid.gain_per_1k_steps_pct, other.gain_per_1k_steps_pct)

    def test_noisy_prm_higher_fp_than_orm(self) -> None:
        rows = simulate_prm_vs_orm()
        orm = rows[0]
        noisy_prm = rows[1]
        self.assertGreater(noisy_prm.false_pos_credit_pct, orm.false_pos_credit_pct * 2.0)

    def test_prm_accuracy_monotone(self) -> None:
        rows = simulate_prm_vs_orm()
        # 65% < 80% < 90%
        self.assertLess(rows[1].credit_f1, rows[2].credit_f1)
        self.assertLess(rows[2].credit_f1, rows[3].credit_f1)

    def test_gae_token_level_vanishes(self) -> None:
        rows = simulate_gae_and_norm()
        token_gae = rows[0]
        turn_gae = rows[2]
        self.assertLess(token_gae.turn1_weight_k6, 0.01)
        self.assertGreater(turn_gae.turn1_weight_k6, 0.70)

    def test_gae_grpo_no_decay(self) -> None:
        rows = simulate_gae_and_norm()
        dr_grpo = rows[-1]
        self.assertEqual(dr_grpo.turn1_weight_k6, 1.0)
        self.assertEqual(dr_grpo.turn1_weight_k20, 1.0)
        self.assertEqual(dr_grpo.long_seq_grad_bias, 1.0)

    def test_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_multiturn_credit.py"), "--scenario", "all"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
