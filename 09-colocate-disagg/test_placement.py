"""Unit tests for RL-09 colocate vs disaggregated placement simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_placement as sp


class TestColocateDisagg(unittest.TestCase):
    def test_naive_colocate_ooms_on_27b_8gpu_h100_while_sleep_l2_fits(self) -> None:
        rows = sp.compute_colocate_memory("qwen3.8-27b", "h100-80g", world_size=8, tp_rollout=2)
        naive, l1, l2 = rows
        self.assertTrue(naive.oom)
        self.assertTrue(l1.oom)
        self.assertFalse(l2.oom)
        self.assertLess(l2.peak_hbm_gib, l1.peak_hbm_gib)
        self.assertLess(l1.peak_hbm_gib, naive.peak_hbm_gib)

    def test_sleep_l2_expands_kv_headroom_and_concurrency(self) -> None:
        rows = sp.compute_colocate_memory("qwen3-8b", "h100-80g", world_size=8, tp_rollout=1)
        naive, _, l2 = rows
        self.assertGreater(l2.kv_headroom_gib, naive.kv_headroom_gib)
        self.assertGreater(l2.max_conc_seqs_4k, naive.max_conc_seqs_4k)

    def test_70b_32gpu_sleep_l2_fits_h100(self) -> None:
        rows = sp.compute_colocate_memory("llama3-70b", "h100-80g", world_size=32, tp_rollout=4)
        naive, _, l2 = rows
        self.assertTrue(naive.oom)
        self.assertFalse(l2.oom)

    def test_sleep_overhead_shrinks_at_longer_responses(self) -> None:
        rows = sp.simulate_sleep_overhead()
        for r in rows:
            self.assertGreater(r.total_switch_s, r.pcie_transfer_s)
            self.assertLess(r.overhead_pct_8k, r.overhead_pct_2k)

    def test_sleep_overhead_inversely_scales_with_pcie_bw(self) -> None:
        slow = sp.simulate_sleep_overhead(pcie_eff_gb_s=24.0)
        fast = sp.simulate_sleep_overhead(pcie_eff_gb_s=48.0)
        for s, f in zip(slow, fast):
            self.assertAlmostEqual(s.pcie_transfer_s / f.pcie_transfer_s, 2.0, places=5)

    def test_optimal_rollout_ratio_formula(self) -> None:
        self.assertAlmostEqual(sp.optimal_rollout_ratio(2400.0, 800.0), 0.75, places=6)
        self.assertAlmostEqual(sp.optimal_rollout_ratio(1000.0, 1000.0), 0.50, places=6)
        with self.assertRaises(ValueError):
            sp.optimal_rollout_ratio(0.0, 800.0)

    def test_pool_ratio_48_16_maximizes_utilization_and_throughput(self) -> None:
        rows = sp.simulate_pool_ratio_sweep()
        best = max(rows, key=lambda r: r.cluster_util_pct)
        self.assertEqual(best.n_rollout, 48)
        self.assertEqual(best.n_train, 16)
        self.assertEqual(best.bottleneck, "完美均衡")
        # Under-allocating rollout (16:48) is rollout-bound; over-allocating (56:8) is train-bound
        self.assertEqual(rows[0].bottleneck, "Rollout受限")
        self.assertEqual(rows[-1].bottleneck, "Train受限")

    def test_cost_crossover_small_low_skew_prefers_colocate(self) -> None:
        rows = sp.simulate_cost_crossover()
        small_low = next(r for r in rows if r.num_gpus == 8 and "低偏斜" in r.skew_label)
        self.assertEqual(small_low.winner, "共置胜出")
        self.assertLess(small_low.colocate_usd_1m, small_low.async_disagg_usd_1m)

    def test_cost_crossover_large_high_skew_prefers_async_disagg(self) -> None:
        rows = sp.simulate_cost_crossover()
        large_high = next(r for r in rows if r.num_gpus == 512 and "高偏斜" in r.skew_label)
        self.assertEqual(large_high.winner, "异步分离胜出")
        self.assertLess(large_high.async_disagg_usd_1m, large_high.colocate_usd_1m)

    def test_sync_disagg_always_more_expensive_than_async_disagg(self) -> None:
        for r in sp.simulate_cost_crossover():
            self.assertGreater(r.sync_disagg_usd_1m, r.async_disagg_usd_1m)

    def test_cli_runs_all_scenarios(self) -> None:
        self.assertEqual(sp.main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
