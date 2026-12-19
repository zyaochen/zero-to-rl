"""Unit tests for RL-13 FSDP2 & Megatron hybrid parallel simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_parallel import ParallelConfig, analyze_train_parallel, simulate_reshard

from common.rl_specs import GPUS, MODELS


class TestHybridParallel(unittest.TestCase):
    def test_dp_calculation_and_divisibility(self) -> None:
        cfg = ParallelConfig("megatron", world_size=64, tp=4, pp=2, cp=2)
        self.assertEqual(cfg.dp, 4)
        bad = ParallelConfig("megatron", world_size=64, tp=6, pp=2, cp=1)
        with self.assertRaises(ValueError):
            _ = bad.dp

    def test_cp_and_full_checkpointing_reduce_activation_memory(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        no_cp = analyze_train_parallel(
            m, g, ParallelConfig("fsdp2", 64, tp=4, cp=1, zero_stage=3, checkpointing="selective"), seq_len=16384
        )
        with_cp = analyze_train_parallel(
            m, g, ParallelConfig("fsdp2", 64, tp=4, cp=2, zero_stage=3, checkpointing="full"), seq_len=16384
        )
        self.assertLess(with_cp.act_gib, no_cp.act_gib)
        self.assertTrue(with_cp.fits_hbm)

    def test_oom_detected_when_model_exceeds_hbm(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        g = GPUS["h100-80g"]
        # 8 GPUs cannot hold 671B model + FP32 AdamW
        res = analyze_train_parallel(m, g, ParallelConfig("fsdp2", 8, tp=1, zero_stage=3), seq_len=8192)
        self.assertFalse(res.fits_hbm)
        self.assertGreater(res.total_gib, g.hbm_gib)

    def test_moe_671b_fits_on_256_h200(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        g = GPUS["h200-141g"]
        res = analyze_train_parallel(
            m, g, ParallelConfig("megatron", 256, tp=4, pp=4, cp=1, ep=8, zero_stage=1, checkpointing="full"), seq_len=16384
        )
        self.assertTrue(res.fits_hbm)
        self.assertLess(res.total_gib, g.hbm_gib * 0.92)

    def test_pp_bubble_formula_exact(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        # world=64, tp=4, pp=4, cp=1 -> dp=4; global_batch=64, mbs=1 -> M=16 microbatches
        # PP bubble = (4 - 1) / (4 - 1 + 16) = 3 / 19
        res = analyze_train_parallel(
            m, g, ParallelConfig("megatron", 64, tp=4, pp=4, cp=1, zero_stage=1),
            seq_len=8192, micro_batch=1, global_batch_seqs=64,
        )
        self.assertAlmostEqual(res.pp_bubble_pct, 100.0 * 3.0 / 19.0, places=4)
        # Interleaved 1F1B (VPP=2): (PP - 1) / (PP - 1 + V * M) = 3 / (3 + 32) = 3 / 35
        res_vpp = analyze_train_parallel(
            m, g, ParallelConfig("megatron", 64, tp=4, pp=4, cp=1, vpp=2, zero_stage=1),
            seq_len=8192, micro_batch=1, global_batch_seqs=64,
        )
        self.assertAlmostEqual(res_vpp.pp_bubble_pct, 100.0 * 3.0 / 35.0, places=4)
        self.assertLess(res_vpp.pp_bubble_pct, res.pp_bubble_pct)

    def test_pp1_has_zero_pp_bubble(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        res = analyze_train_parallel(m, g, ParallelConfig("fsdp2", 64, tp=4, pp=1, cp=2))
        self.assertAlmostEqual(res.pp_bubble_pct, 0.0, places=6)

    def test_aligned_tp_pp1_reshard_beats_pp_collapse(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        infer = ParallelConfig("vllm", 64, tp=8, pp=1)
        aligned = simulate_reshard(m, g, ParallelConfig("megatron", 64, tp=8, pp=1, zero_stage=1), infer)
        pp_col = simulate_reshard(m, g, ParallelConfig("megatron", 64, tp=4, pp=2, zero_stage=1), infer)
        self.assertLess(aligned.t_reshard_s, pp_col.t_reshard_s)
        self.assertAlmostEqual(aligned.ib_gib, 0.0, places=5)
        self.assertGreater(pp_col.ib_gib, 0.0)

    def test_larger_pp_increases_ib_collapse_traffic(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        infer = ParallelConfig("vllm", 64, tp=8, pp=1)
        pp2 = simulate_reshard(m, g, ParallelConfig("megatron", 64, tp=8, pp=2, zero_stage=1), infer)
        pp4 = simulate_reshard(m, g, ParallelConfig("megatron", 64, tp=8, pp=4, zero_stage=1), infer)
        self.assertGreater(pp4.ib_gib, pp2.ib_gib)
        self.assertGreater(pp4.t_reshard_s, pp2.t_reshard_s)

    def test_ep_mismatch_adds_reshard_traffic(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        g = GPUS["h200-141g"]
        same_ep = simulate_reshard(
            m, g,
            ParallelConfig("megatron", 256, tp=4, pp=4, ep=8, zero_stage=1),
            ParallelConfig("vllm", 256, tp=8, pp=1, ep=8),
            dtype_bytes=1.02,
        )
        diff_ep = simulate_reshard(
            m, g,
            ParallelConfig("megatron", 256, tp=4, pp=4, ep=8, zero_stage=1),
            ParallelConfig("vllm", 256, tp=1, pp=1, ep=32),
            dtype_bytes=1.02,
        )
        self.assertGreater(diff_ep.ib_gib, same_ep.ib_gib)
        self.assertGreater(diff_ep.t_reshard_s, same_ep.t_reshard_s)

    def test_fsdp2_unshard_stays_zero_ib_within_single_node(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        res = simulate_reshard(
            m, g,
            ParallelConfig("fsdp2", 8, tp=1, pp=1, zero_stage=3),
            ParallelConfig("vllm", 8, tp=1, pp=1),
        )
        self.assertAlmostEqual(res.ib_gib, 0.0, places=5)
        self.assertGreater(res.nvlink_gib, 0.0)

    def test_invalid_checkpointing_raises(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        with self.assertRaises(ValueError):
            analyze_train_parallel(m, g, ParallelConfig("fsdp2", 8, checkpointing="magic"))

    def test_cli_runs_cleanly(self) -> None:
        script = Path(__file__).resolve().parent / "sim_parallel.py"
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
