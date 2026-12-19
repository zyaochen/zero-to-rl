"""Unit tests for RL-14 Agentic RL sandbox pool simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_sandbox_pool import (
    RUNTIMES,
    simulate_async_scheduler,
    simulate_cold_start,
    simulate_pool_capacity,
    simulate_timeout_sweep,
)


class TestSandboxPool(unittest.TestCase):
    def test_cold_start_ordering(self) -> None:
        rows = simulate_cold_start()
        self.assertEqual(len(rows), 4)
        totals = [r.episode_total_s for r in rows]
        self.assertGreater(totals[0], totals[1])
        self.assertGreater(totals[1], totals[2])
        self.assertGreater(totals[2], totals[3])

    def test_warm_pool_highest_throughput(self) -> None:
        rows = simulate_cold_start()
        by_name = {r.runtime: r for r in rows}
        self.assertGreater(
            by_name["Pre-warmed Pool"].eff_tok_per_s_per_gpu,
            by_name["Docker Cold Start"].eff_tok_per_s_per_gpu,
        )
        self.assertGreater(
            by_name["Pre-warmed Pool"].gpu_busy_pct,
            by_name["Docker Cold Start"].gpu_busy_pct,
        )

    def test_cold_start_different_model(self) -> None:
        rows_8b = simulate_cold_start(model_key="qwen3-8b")
        rows_27b = simulate_cold_start(model_key="qwen3.8-27b")
        self.assertGreater(rows_27b[0].episode_llm_s, rows_8b[0].episode_llm_s)

    def test_timeout_sweep_monotonic_false_kill(self) -> None:
        rows = simulate_timeout_sweep()
        self.assertEqual(len(rows), 6)
        for i in range(len(rows) - 1):
            self.assertGreaterEqual(rows[i].false_kill_pct, rows[i + 1].false_kill_pct)

    def test_timeout_sweep_monotonic_makespan(self) -> None:
        rows = simulate_timeout_sweep()
        for i in range(len(rows) - 1):
            self.assertLessEqual(rows[i].batch_makespan_s, rows[i + 1].batch_makespan_s)

    def test_timeout_sweet_spot_beats_extremes(self) -> None:
        rows = simulate_timeout_sweep()
        by_to = {r.timeout_s: r for r in rows}
        self.assertGreater(by_to[30.0].valid_traj_per_min, by_to[300.0].valid_traj_per_min)
        self.assertGreater(by_to[30.0].valid_traj_per_min, by_to[10.0].valid_traj_per_min)

    def test_timeout_deterministic_seed(self) -> None:
        r1 = simulate_timeout_sweep(seed=123)
        r2 = simulate_timeout_sweep(seed=123)
        self.assertEqual(r1, r2)

    def test_pool_capacity_scaling(self) -> None:
        rows = simulate_pool_capacity()
        self.assertEqual([r.concurrency for r in rows], [256, 512, 1024, 2048])
        for i in range(len(rows) - 1):
            self.assertGreater(rows[i + 1].total_sandboxes, rows[i].total_sandboxes)
            self.assertGreater(rows[i + 1].cpu_nodes_128c, rows[i].cpu_nodes_128c)
            self.assertGreater(rows[i + 1].sandbox_usd_hr, rows[i].sandbox_usd_hr)

    def test_pool_capacity_warm_buffer_positive(self) -> None:
        rows = simulate_pool_capacity()
        for r in rows:
            self.assertGreater(r.warm_standby, 0)
            self.assertEqual(r.total_sandboxes, r.concurrency + r.warm_standby)
            self.assertGreater(r.sandbox_cost_share_pct, 0.0)
            self.assertLess(r.sandbox_cost_share_pct, 50.0)

    def test_async_scheduler_cuts_tail_wall(self) -> None:
        rows = simulate_async_scheduler()
        self.assertEqual(len(rows), 4)
        sync_row = rows[0]
        for async_row in rows[1:]:
            self.assertLess(async_row.step_wall_s, sync_row.step_wall_s)
            self.assertGreater(async_row.speedup_vs_sync, 1.0)
            self.assertGreater(async_row.gpu_util_pct, sync_row.gpu_util_pct)

    def test_async_overprov_waste_increases(self) -> None:
        rows = simulate_async_scheduler()
        self.assertLess(rows[1].wasted_tool_pct, rows[3].wasted_tool_pct)

    def test_runtimes_registry_complete(self) -> None:
        self.assertEqual(len(RUNTIMES), 4)
        for spec in RUNTIMES.values():
            self.assertGreater(spec.boot_ms, 0.0)
            self.assertGreater(spec.ram_gib_per_env, 0.0)

    def test_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_sandbox_pool.py"), "--scenario", "all"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
