"""Unit tests for RL-10 weight sync simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_weight_sync import compute_payload, simulate_weight_sync

from common.rl_specs import GIB, GPUS, MODELS


class TestWeightSync(unittest.TestCase):
    def test_bf16_payload_matches_model_weight(self) -> None:
        m = MODELS["llama3-70b"]
        p = compute_payload(m, "bf16")
        self.assertAlmostEqual(p.total_gib, m.weight_gib(2.0), places=5)
        self.assertAlmostEqual(p.total_bytes, 70.6e9 * 2.0, places=1)

    def test_fp8_roughly_half_of_bf16(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        bf16 = compute_payload(m, "bf16")
        fp8 = compute_payload(m, "fp8")
        ratio = fp8.total_bytes / bf16.total_bytes
        self.assertGreater(ratio, 0.50)
        self.assertLess(ratio, 0.52)

    def test_moe_syncs_full_params_not_active(self) -> None:
        moe = MODELS["qwen3.5-35b-a3b"]
        p = compute_payload(moe, "bf16")
        expected_full_gib = moe.params_b * 1e9 * 2.0 / GIB
        active_only_gib = moe.active_params_b * 1e9 * 2.0 / GIB
        self.assertAlmostEqual(p.total_gib, expected_full_gib, places=4)
        self.assertGreater(p.total_gib, active_only_gib * 10.0)

    def test_lora_payload_matches_ch03_all_linear_formula(self) -> None:
        m = MODELS["llama3-70b"]
        bf16 = compute_payload(m, "bf16")
        lora = compute_payload(m, "lora", lora_rank=64)
        self.assertLess(lora.total_bytes / bf16.total_bytes, 0.02)
        h = m.hidden_size
        q_dim = m.num_q_heads * m.head_dim
        kv_dim = m.num_kv_heads * m.head_dim
        expected_params = m.layers * (
            64 * (h + q_dim)
            + 2 * 64 * (h + kv_dim)
            + 64 * (q_dim + h)
            + 3 * 64 * (h + m.intermediate_size)
        )
        self.assertAlmostEqual(lora.total_bytes, expected_params * 2.0, places=1)

    def test_colocate_ipc_faster_than_disagg_bcast_and_disk(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        ipc = simulate_weight_sync(m, g, transport="colocate_ipc", train_gpus=64, infer_gpus=64, tp_train=4, tp_infer=8)
        bcast = simulate_weight_sync(m, g, transport="disagg_nccl_bcast", train_gpus=32, infer_gpus=32, tp_train=4, tp_infer=8)
        disk = simulate_weight_sync(m, g, transport="checkpoint_disk", train_gpus=32, infer_gpus=32, tp_train=4, tp_infer=8)
        self.assertLess(ipc.t_total_s, bcast.t_total_s)
        self.assertLess(bcast.t_total_s, disk.t_total_s)
        self.assertGreater(disk.t_total_s / bcast.t_total_s, 5.0)

    def test_bucket_overlap_respects_physical_bounds(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        res = simulate_weight_sync(
            m, g, transport="disagg_nccl_bcast", train_gpus=32, infer_gpus=32,
            tp_train=4, tp_infer=8, num_buckets=16,
        )
        t1 = res.t_gather_s + res.t_cast_s
        t2 = res.t_transport_s
        pipelined = res.t_total_s - res.t_engine_s
        self.assertGreaterEqual(pipelined, max(t1, t2) - 1e-9)
        self.assertLessEqual(pipelined, t1 + t2 + 1e-9)

    def test_peak_buffer_decreases_monotonically_with_buckets(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        bufs = [
            simulate_weight_sync(m, g, transport="disagg_nccl_bcast", num_buckets=b).peak_buffer_gib
            for b in (1, 4, 16, 64)
        ]
        self.assertGreater(bufs[0], bufs[1])
        self.assertGreater(bufs[1], bufs[2])
        self.assertGreater(bufs[2], bufs[3])

    def test_fp8_speeds_up_disagg_broadcast(self) -> None:
        m = MODELS["deepseek-v3-671b"]
        g = GPUS["h200-141g"]
        bf16 = simulate_weight_sync(m, g, transport="disagg_nccl_bcast", dtype_mode="bf16", train_gpus=128, infer_gpus=128, tp_train=8, tp_infer=8)
        fp8 = simulate_weight_sync(m, g, transport="disagg_nccl_bcast", dtype_mode="fp8", train_gpus=128, infer_gpus=128, tp_train=8, tp_infer=8)
        self.assertLess(fp8.t_total_s, bf16.t_total_s)

    def test_p2p_fanout_congestion_slower_than_tree_bcast(self) -> None:
        m = MODELS["llama3-70b"]
        g = GPUS["h100-80g"]
        # 16 train GPUs (DP=4) broadcasting to 48 infer GPUs (6 replicas)
        bcast = simulate_weight_sync(m, g, transport="disagg_nccl_bcast", train_gpus=16, infer_gpus=48, tp_train=4, tp_infer=8)
        p2p = simulate_weight_sync(m, g, transport="disagg_p2p_reshard", train_gpus=16, infer_gpus=48, tp_train=4, tp_infer=8)
        self.assertLess(bcast.t_transport_s, p2p.t_transport_s)
        self.assertLess(bcast.t_total_s, p2p.t_total_s)

    def test_tp_aligned_colocate_faster_than_mismatched(self) -> None:
        m = MODELS["qwen3.8-27b"]
        g = GPUS["h100-80g"]
        aligned = simulate_weight_sync(m, g, transport="colocate_ipc", train_gpus=8, infer_gpus=8, tp_train=4, tp_infer=4)
        mismatch = simulate_weight_sync(m, g, transport="colocate_ipc", train_gpus=8, infer_gpus=8, tp_train=2, tp_infer=4)
        self.assertLess(aligned.t_transport_s, mismatch.t_transport_s)

    def test_invalid_inputs_raise(self) -> None:
        m = MODELS["qwen3-8b"]
        g = GPUS["h100-80g"]
        with self.assertRaises(ValueError):
            compute_payload(m, "int3")
        with self.assertRaises(ValueError):
            simulate_weight_sync(m, g, num_buckets=0)
        with self.assertRaises(ValueError):
            simulate_weight_sync(m, g, transport="unknown")

    def test_cli_runs_cleanly(self) -> None:
        script = Path(__file__).resolve().parent / "sim_weight_sync.py"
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
