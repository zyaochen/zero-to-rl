"""Unit tests for RL-12 asynchronous off-policy RL simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_async_rl import (
    compare_is_estimators,
    evaluate_staleness,
    simulate_pool_split,
    simulate_staleness_control,
)

from common.rl_specs import GPUS, MODELS


class TestAsyncRl(unittest.TestCase):
    def test_system_rate_bounded_by_producer_and_consumer(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        for r_gpus in (56, 48, 32, 16):
            res = simulate_pool_split(m, g, total_gpus=64, rollout_gpus=r_gpus)
            self.assertAlmostEqual(
                res.system_seq_s,
                min(res.gen_rate_seq_s, res.train_rate_seq_s),
                places=6,
            )

    def test_balanced_async_beats_sync_baseline(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        best = max(
            (simulate_pool_split(m, g, total_gpus=64, rollout_gpus=r) for r in (56, 48, 40, 32)),
            key=lambda x: x.system_seq_s,
        )
        self.assertGreater(best.speedup_vs_sync, 1.4)
        self.assertGreater(best.cluster_util_pct, 75.0)

    def test_zero_staleness_has_perfect_ess_and_zero_clip(self) -> None:
        st_tok = evaluate_staleness(0, granularity="token")
        st_seq = evaluate_staleness(0, granularity="sequence")
        self.assertAlmostEqual(st_tok.ess_ratio, 1.0, places=6)
        self.assertAlmostEqual(st_seq.ess_ratio, 1.0, places=6)
        self.assertAlmostEqual(st_tok.clip_frac_pct, 0.0, places=6)

    def test_ess_decreases_with_staleness(self) -> None:
        ess_1 = evaluate_staleness(1, granularity="token").ess_ratio
        ess_4 = evaluate_staleness(4, granularity="token").ess_ratio
        ess_16 = evaluate_staleness(16, granularity="token").ess_ratio
        self.assertGreater(ess_1, ess_4)
        self.assertGreater(ess_4, ess_16)
        self.assertGreater(ess_16, 0.0)
        self.assertLessEqual(ess_1, 1.0)

    def test_sequence_level_is_collapses_much_faster_than_token_level(self) -> None:
        tok = evaluate_staleness(4, granularity="token", seq_len=2048)
        seq = evaluate_staleness(4, granularity="sequence", seq_len=2048)
        self.assertLess(seq.ess_ratio, tok.ess_ratio * 0.5)
        self.assertGreater(seq.clip_frac_pct, tok.clip_frac_pct)

    def test_tis_and_ppo_clip_reduce_variance_vs_naive_is(self) -> None:
        metrics = {m.name: m for m in compare_is_estimators(tau=8)}
        self.assertLess(metrics["tis_vtrace_c2"].weight_variance, metrics["naive_is"].weight_variance)
        self.assertLess(metrics["ppo_clip_0.2"].weight_variance, metrics["naive_is"].weight_variance)
        self.assertGreater(metrics["tis_vtrace_c2"].ess_ratio, metrics["naive_is"].ess_ratio)

    def test_asymmetric_clip_clips_less_than_symmetric_clip(self) -> None:
        metrics = {m.name: m for m in compare_is_estimators(tau=4)}
        self.assertLessEqual(
            metrics["asym_clip_0.28"].clip_or_trunc_pct,
            metrics["ppo_clip_0.2"].clip_or_trunc_pct,
        )

    def test_staleness_control_has_interior_goodput_peak(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        rows = simulate_staleness_control(m, g, total_gpus=64, rollout_gpus=48)
        best = max(rows, key=lambda r: r["eff_goodput_seq_s"])
        # Peak effective goodput should occur at finite bounded tau_max (between 1 and 8),
        # beating both tau_max=0 (sync) and overly stale tau_max=16.
        self.assertIn(int(best["tau_max"]), (1, 2, 4, 8))
        sync_gp = rows[0]["eff_goodput_seq_s"]
        stale_gp = rows[-1]["eff_goodput_seq_s"]
        self.assertGreater(best["eff_goodput_seq_s"], sync_gp)
        self.assertGreater(best["eff_goodput_seq_s"], stale_gp)

    def test_raw_throughput_monotonic_with_tau_max(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        rows = simulate_staleness_control(m, g, total_gpus=64, rollout_gpus=48)
        raws = [r["raw_seq_s"] for r in rows]
        self.assertEqual(raws, sorted(raws))

    def test_invalid_inputs_raise(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        with self.assertRaises(ValueError):
            simulate_pool_split(m, g, total_gpus=64, rollout_gpus=64)
        with self.assertRaises(ValueError):
            evaluate_staleness(-1)
        with self.assertRaises(ValueError):
            evaluate_staleness(2, granularity="invalid")

    def test_40r_24t_split_maximizes_cluster_utilization(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        splits = [simulate_pool_split(m, g, total_gpus=64, rollout_gpus=r) for r in (56, 48, 40, 32, 24)]
        best = max(splits, key=lambda x: x.system_seq_s)
        self.assertEqual(best.rollout_gpus, 40)
        self.assertGreater(best.cluster_util_pct, 85.0)

    def test_cli_runs_cleanly(self) -> None:
        script = Path(__file__).resolve().parent / "sim_async_rl.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
