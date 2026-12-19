"""Unit tests for RL-17 cluster capacity and TCO simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_cluster_cost import (
    simulate_gpu_split_sweep,
    simulate_hardware_comparison,
    simulate_production_tco,
    simulate_scaling_ladder,
)


class TestClusterCost(unittest.TestCase):
    def test_ladder_five_tiers(self) -> None:
        rows = simulate_scaling_ladder()
        self.assertEqual(len(rows), 5)
        self.assertEqual([r.gpus for r in rows], [8, 32, 32, 128, 512])

    def test_ladder_moe_faster_than_dense_same_gpus(self) -> None:
        rows = simulate_scaling_ladder()
        dense_27b = rows[1]
        moe_35b = rows[2]
        self.assertLess(moe_35b.step_s, dense_27b.step_s)
        self.assertGreater(moe_35b.eff_tok_s, dense_27b.eff_tok_s)

    def test_ladder_positive_times_and_costs(self) -> None:
        for r in simulate_scaling_ladder():
            self.assertGreater(r.rollout_s, 0.0)
            self.assertGreater(r.train_s, 0.0)
            self.assertGreater(r.sync_s, 0.0)
            self.assertAlmostEqual(r.step_s, round(r.rollout_s + r.train_s + r.sync_s, 1), delta=0.2)
            self.assertGreater(r.run_1k_usd, 0.0)

    def test_split_colocated_beats_extreme_disagg(self) -> None:
        rows = simulate_gpu_split_sweep()
        self.assertEqual(len(rows), 6)
        colocated = rows[0]
        balanced_disagg = rows[1]
        extreme_high = rows[-1]
        # Colocated accounts for FSDP offload/switch + global rollout tail barrier (>5% bubble)
        self.assertGreater(colocated.bubble_pct, 5.0)
        self.assertLess(colocated.bubble_pct, 20.0)
        # Balanced disaggregated (25% rollout) overlaps phases to beat colocated wall time
        self.assertLess(balanced_disagg.step_s, colocated.step_s)
        # Extreme misallocated disaggregated (87% rollout) explodes bubble & wall time
        self.assertLess(colocated.step_s, extreme_high.step_s)
        self.assertLess(colocated.bubble_pct, extreme_high.bubble_pct)
        self.assertGreater(extreme_high.bubble_pct, 75.0)

    def test_mla_keeps_671b_rollout_balanced_on_512_h200(self) -> None:
        rows = simulate_scaling_ladder()
        frontier = rows[-1]
        self.assertEqual(frontier.gpus, 512)
        # MLA (68.625 KiB/tok) prevents MHA multi-wave KV explosion (>400s)
        self.assertLess(frontier.rollout_s, 100.0)
        # Colocated 671B sync includes both NVLink reshard and PCIe FSDP offload
        self.assertGreater(frontier.sync_s, 7.5)

    def test_split_rollout_time_decreases_with_more_rollout_gpus(self) -> None:
        rows = simulate_gpu_split_sweep()[1:]
        for i in range(len(rows) - 1):
            self.assertGreaterEqual(rows[i].rollout_s, rows[i + 1].rollout_s)
            self.assertLessEqual(rows[i].train_s, rows[i + 1].train_s)

    def test_split_sum_equals_total_gpus(self) -> None:
        for r in simulate_gpu_split_sweep(total_gpus=128)[1:]:
            self.assertEqual(r.rollout_gpus + r.train_gpus, 128)

    def test_hardware_four_skus(self) -> None:
        rows = simulate_hardware_comparison()
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertGreater(r.min_gpus_zero3, 0)
            self.assertGreater(r.total_run_usd, 0.0)
            self.assertGreater(r.usd_per_m_gen_tok, 0.0)

    def test_hardware_h200_needs_fewer_min_gpus_than_h100(self) -> None:
        rows = simulate_hardware_comparison()
        by_gpu = {r.gpu_name: r for r in rows}
        self.assertLessEqual(
            by_gpu["H200 SXM 141G"].min_gpus_zero3,
            by_gpu["H100 SXM 80G"].min_gpus_zero3,
        )

    def test_hardware_b200_64_faster_or_cheaper_than_h100_128(self) -> None:
        rows = simulate_hardware_comparison()
        by_gpu = {r.gpu_name: r for r in rows}
        self.assertLess(
            by_gpu["B200 SXM 180G"].total_run_usd,
            by_gpu["H100 SXM 80G"].total_run_usd,
        )

    def test_tco_tax_reduces_total_cost(self) -> None:
        rows = simulate_production_tco()
        self.assertEqual(len(rows), 3)
        self.assertGreater(rows[0].total_campaign_usd, rows[1].total_campaign_usd)
        self.assertGreater(rows[1].total_campaign_usd, rows[2].total_campaign_usd)
        self.assertGreater(rows[0].usd_per_pct_pass1, rows[2].usd_per_pct_pass1)

    def test_tco_components_sum(self) -> None:
        for r in simulate_production_tco():
            expected = (
                r.gpu_compute_usd
                + r.cpu_sandbox_usd
                + r.storage_net_usd
                + r.eval_cluster_usd
                + r.instability_tax_usd
            )
            self.assertAlmostEqual(r.total_campaign_usd, expected, delta=5.0)

    def test_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_cluster_cost.py"), "--scenario", "all"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
