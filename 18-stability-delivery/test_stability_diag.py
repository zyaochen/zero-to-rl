"""Unit tests for RL-18 training stability and delivery diagnostic simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_stability_diag import (
    FAULT_CATALOG,
    evaluate_readiness_gates,
    simulate_determinism_audit,
    simulate_precision_parity,
    triage_telemetry,
)


class TestStabilityDiag(unittest.TestCase):
    def test_precision_fp8_higher_drift_than_bf16(self) -> None:
        rows = simulate_precision_parity()
        self.assertEqual(len(rows), 6)
        dense_bf16_8k = rows[1]
        dense_fp8_8k = rows[3]
        self.assertGreater(dense_fp8_8k.mean_abs_dlogp, dense_bf16_8k.mean_abs_dlogp)
        self.assertGreater(dense_fp8_8k.seq_is_ratio_p99, dense_bf16_8k.seq_is_ratio_p99)

    def test_precision_moe_fp8_worst_drift(self) -> None:
        rows = simulate_precision_parity()
        moe_fp8 = rows[-1]
        self.assertGreater(moe_fp8.p99_abs_dlogp, rows[0].p99_abs_dlogp * 5)
        self.assertGreater(moe_fp8.uncorrected_clip_pct, 30.0)

    def test_precision_tis_bounds_bias(self) -> None:
        for r in simulate_precision_parity():
            self.assertLess(r.tis_corrected_bias, 0.01)

    def test_precision_deterministic_seed(self) -> None:
        self.assertEqual(simulate_precision_parity(seed=77), simulate_precision_parity(seed=77))

    def test_determinism_overhead_vs_drift_tradeoff(self) -> None:
        rows = simulate_determinism_audit()
        self.assertEqual(len(rows), 4)
        self.assertFalse(rows[0].bitwise_repro)
        self.assertTrue(rows[-1].bitwise_repro)
        self.assertEqual(rows[-1].resume_loss_delta, 0.0)
        self.assertGreater(rows[-1].throughput_overhead_pct, rows[0].throughput_overhead_pct)

    def test_fault_catalog_has_exact_12_unique_classes(self) -> None:
        self.assertEqual(len(FAULT_CATALOG), 12)
        codes = [f.code for f in FAULT_CATALOG]
        self.assertEqual(codes, [f"F{i:02d}" for i in range(1, 13)])

    def test_fault_catalog_non_empty_fields(self) -> None:
        for f in FAULT_CATALOG:
            self.assertIn(f.severity, ("P0", "P1"))
            self.assertTrue(f.primary_symptom)
            self.assertTrue(f.root_cause)
            self.assertTrue(f.immediate_action)

    def test_triage_telemetry_healthy_empty(self) -> None:
        self.assertEqual(triage_telemetry(), [])

    def test_triage_telemetry_detects_multiple_faults(self) -> None:
        hits = triage_telemetry(
            is_ratio_p99=3.2,
            env_mask_leak_pct=5.0,
            weight_version_skew=2,
            grad_nan_count=1,
            ref_digest_changed=True,
            sandbox_zombie_rate=1.2,
        )
        self.assertEqual(hits, ["F01", "F02", "F03", "F06", "F08", "F10"])

    def test_readiness_gates_only_clean_build_is_go(self) -> None:
        rows = evaluate_readiness_gates()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].verdict, "NO-GO")
        self.assertEqual(rows[1].verdict, "NO-GO")
        self.assertEqual(rows[2].verdict, "GO")
        self.assertEqual(rows[2].p0_blockers, 0)
        self.assertEqual(rows[2].passed_checks, 16)

    def test_readiness_rto_improves(self) -> None:
        rows = evaluate_readiness_gates()
        self.assertGreater(rows[0].rollback_rto_min, rows[2].rollback_rto_min)

    def test_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_stability_diag.py"), "--scenario", "all"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
