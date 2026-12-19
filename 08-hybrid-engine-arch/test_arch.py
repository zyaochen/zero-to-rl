"""Unit tests for RL-08 RL training system architecture simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_arch as sa


class TestHybridEngineArch(unittest.TestCase):
    def test_step_profile_rollout_dominates_long_response(self) -> None:
        short = sa.estimate_step_profile("qwen3-8b", resp_len=2048, tp_rollout=1)
        long_r = sa.estimate_step_profile("qwen3-8b", resp_len=16384, tp_rollout=1)
        self.assertGreater(long_r.rollout_s, short.rollout_s * 6.0)
        self.assertGreater(long_r.rollout_pct, 75.0)
        self.assertAlmostEqual(
            long_r.total_s,
            long_r.rollout_s + long_r.logprob_s + long_r.verify_s + long_r.train_s + long_r.sync_s,
            places=6,
        )

    def test_step_profile_moe_faster_than_dense_similar_total_params(self) -> None:
        # Qwen3.5-35B-A3B has 3B active vs Qwen3.8-27B 27B active
        moe = sa.estimate_step_profile("qwen3.5-35b-a3b", resp_len=4096, tp_rollout=2)
        dense = sa.estimate_step_profile("qwen3.8-27b", resp_len=4096, tp_rollout=2)
        self.assertLess(moe.train_s, dense.train_s)
        self.assertLess(moe.rollout_s, dense.rollout_s)

    def test_topology_slime_async_beats_verl_and_openrlhf_on_long_cot(self) -> None:
        rows = sa.simulate_topologies()
        by_name = {r.framework: r for r in rows}
        verl = by_name["verl (HybridEngine 共置)"]
        openrlhf = by_name["OpenRLHF (Ray 同步分离)"]
        slime = by_name["slime (异步缓冲分离)"]
        self.assertLess(slime.step_time_s, verl.step_time_s)
        self.assertLess(verl.step_time_s, openrlhf.step_time_s)
        self.assertGreater(slime.throughput_tok_s_gpu, verl.throughput_tok_s_gpu)
        self.assertGreater(slime.gpu_util_pct, verl.gpu_util_pct)
        self.assertEqual(verl.max_staleness, 0)
        self.assertEqual(slime.max_staleness, 1)

    def test_topology_verl_colocate_beats_naive_sync_disagg(self) -> None:
        rows = sa.simulate_topologies()
        verl = rows[0]
        openrlhf = rows[1]
        self.assertLess(verl.step_time_s, openrlhf.step_time_s)
        self.assertGreater(verl.gpu_util_pct, openrlhf.gpu_util_pct)

    def test_async_staleness_increases_throughput_and_reduces_ess(self) -> None:
        rows = sa.simulate_async_staleness()
        self.assertEqual(len(rows), 4)
        # Step time decreases from k=0 to k=1..4
        self.assertGreater(rows[0].step_time_s, rows[1].step_time_s)
        self.assertGreater(rows[1].throughput_tok_s_gpu, rows[0].throughput_tok_s_gpu)
        # ESS ratio strictly decreases as staleness k grows
        ess = [r.ess_ratio for r in rows]
        self.assertEqual(ess[0], 1.0)
        for i in range(len(ess) - 1):
            self.assertGreater(ess[i], ess[i + 1])

    def test_async_staleness_bubble_drops_sharply_at_k1(self) -> None:
        rows = sa.simulate_async_staleness()
        self.assertLess(rows[1].bubble_pct, rows[0].bubble_pct)

    def test_control_plane_driver_bottleneck_grows_linearly(self) -> None:
        rows = sa.simulate_control_plane_scaling()
        r8 = rows[0]
        r512 = rows[-1]
        self.assertEqual(r8.num_gpus, 8)
        self.assertEqual(r512.num_gpus, 512)
        self.assertGreater(r512.driver_data_pass_s, r8.driver_data_pass_s * 30.0)
        self.assertLess(r512.spmd_meta_rpc_s, 0.5)
        self.assertGreater(r512.speedup_x, 100.0)

    def test_control_plane_spmd_memory_stays_small(self) -> None:
        rows = sa.simulate_control_plane_scaling()
        for r in rows:
            self.assertLess(r.spmd_mem_gib, 2.0)
        self.assertGreater(rows[-1].driver_mem_gib, 300.0)

    def test_all_step_profiles_positive(self) -> None:
        for r in sa.simulate_step_profiles():
            self.assertGreater(r.rollout_s, 0.0)
            self.assertGreater(r.train_s, 0.0)
            self.assertGreater(r.rollout_pct, 0.0)
            self.assertLess(r.rollout_pct, 100.0)

    def test_cli_runs_all_scenarios(self) -> None:
        self.assertEqual(sa.main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
