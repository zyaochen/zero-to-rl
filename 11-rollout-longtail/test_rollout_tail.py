"""Unit tests for RL-11 long-tail rollout simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_rollout_tail import (
    decode_step_time_s,
    sample_heavy_tail_lengths,
    simulate_replica_imbalance,
    simulate_strategies,
    simulate_sync_drain,
    summarize_lengths,
)

from common.rl_specs import GPUS, MODELS


class TestRolloutTail(unittest.TestCase):
    def test_heavy_tail_quantiles_ordered(self) -> None:
        lens = sample_heavy_tail_lengths(512, max_len=32768, seed=42)
        st = summarize_lengths(lens)
        self.assertLess(st.p50, st.mean)
        self.assertLess(st.mean, st.p95)
        self.assertLessEqual(st.p95, st.p99)
        self.assertLessEqual(st.p99, st.max_len)
        self.assertLessEqual(st.max_len, 32768)

    def test_reproducible_seed(self) -> None:
        a = sample_heavy_tail_lengths(200, seed=123)
        b = sample_heavy_tail_lengths(200, seed=123)
        self.assertEqual(a, b)

    def test_extreme_value_amplification_with_batch_size(self) -> None:
        st_small = summarize_lengths(sample_heavy_tail_lengths(64, max_len=32768, seed=42))
        st_large = summarize_lengths(sample_heavy_tail_lengths(2048, max_len=32768, seed=42))
        self.assertGreaterEqual(st_large.max_len, st_small.max_len)
        self.assertGreaterEqual(st_large.token_bubble_pct, st_small.token_bubble_pct)

    def test_decode_step_latency_monotonic_in_kv_and_batch(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        t_small_kv = decode_step_time_s(m, g, active_batch=32, total_kv_tokens=32 * 2048, tp=4)
        t_large_kv = decode_step_time_s(m, g, active_batch=32, total_kv_tokens=32 * 16384, tp=4)
        self.assertGreater(t_large_kv, t_small_kv)

        t_b1 = decode_step_time_s(m, g, active_batch=1, total_kv_tokens=4096, tp=4)
        t_b128 = decode_step_time_s(m, g, active_batch=128, total_kv_tokens=128 * 4096, tp=4)
        self.assertGreater(t_b128, t_b1)
        # Throughput per GPU at batch=128 must vastly exceed batch=1.
        self.assertGreater(128.0 / t_b128, 10.0 * (1.0 / t_b1))

    def test_sync_drain_trace_shows_throughput_collapse(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        lens = sample_heavy_tail_lengths(256, max_len=32768, seed=42)
        total_s, trace = simulate_sync_drain(lens, m, g, tp=4, max_concurrency=128)
        self.assertGreater(total_s, 0.0)
        self.assertGreater(len(trace), 5)
        peak_tps = max(p["tok_per_s_gpu"] for p in trace)
        tail_tps = trace[-1]["tok_per_s_gpu"]
        self.assertLess(tail_tps, peak_tps * 0.25)

    def test_partial_rollout_beats_sync_barrier_without_dropping_long_traces(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        res = {r.strategy: r for r in simulate_strategies(m, g, num_prompts=64, group_size=8, tp=4)}
        sync_r = res["sync_barrier"]
        partial_r = res["partial_rollout"]
        self.assertLess(partial_r.wall_time_s, sync_r.wall_time_s)
        self.assertGreater(partial_r.eff_tok_per_s_gpu, sync_r.eff_tok_per_s_gpu)
        self.assertLess(partial_r.bubble_pct, sync_r.bubble_pct)
        self.assertAlmostEqual(partial_r.long_survival_pct, 100.0)

    def test_hard_truncation_destroys_long_traces(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        res = {r.strategy: r for r in simulate_strategies(m, g, num_prompts=64, group_size=8, tp=4)}
        trunc_r = res["hard_trunc_8k"]
        self.assertLess(trunc_r.long_survival_pct, 10.0)
        self.assertGreater(trunc_r.wasted_tokens, 0)

    def test_oversample_incurs_wasted_tokens_but_faster_than_sync(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        res = {r.strategy: r for r in simulate_strategies(m, g, num_prompts=64, group_size=8, tp=4)}
        self.assertGreater(res["oversample_1.35x"].wasted_tokens, 0)
        self.assertLess(res["oversample_1.35x"].wall_time_s, res["sync_barrier"].wall_time_s)

    def test_dynamic_pull_beats_static_shard_at_16_replicas(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        r = simulate_replica_imbalance(m, g, num_replicas=16, seqs_per_replica=64, tp=4, seed=7)
        self.assertLessEqual(r["dynamic_max_s"], r["static_max_s"])
        self.assertLessEqual(r["dynamic_skew_pct"], r["static_skew_pct"])

    def test_single_replica_has_zero_skew_and_exact_unit_speedup(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        r = simulate_replica_imbalance(m, g, num_replicas=1, seqs_per_replica=64, tp=4, seed=7)
        self.assertAlmostEqual(r["static_skew_pct"], 0.0, places=5)
        self.assertAlmostEqual(r["dynamic_skew_pct"], 0.0, places=5)
        self.assertAlmostEqual(r["dynamic_max_s"], r["static_max_s"], places=5)
        self.assertAlmostEqual(r["speedup"], 1.0, places=5)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            sample_heavy_tail_lengths(0)
        with self.assertRaises(ValueError):
            sample_heavy_tail_lengths(10, min_len=500, max_len=200)
        with self.assertRaises(ValueError):
            summarize_lengths([])

    def test_cli_runs_cleanly(self) -> None:
        script = Path(__file__).resolve().parent / "sim_rollout_tail.py"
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
