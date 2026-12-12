"""Check that published peak values can be recovered from the numerical tables."""
import csv
import json
from pathlib import Path
import unittest

DATA = Path(__file__).resolve().parents[1] / "examples"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


class Examples(unittest.TestCase):
    def test_peak_is_an_observation(self):
        summary = load("summary.json")
        self.assertEqual(
            set(summary), {"original_5", "ground_5", "calibrated_3", "calibrated_5", "calibrated_7"}
        )
        for k, r in summary.items():
            with (DATA / (k + ".csv")).open(encoding="utf8", newline="") as fp:
                rows = list(csv.DictReader(fp))
            grid = {int(p["hz"]): float(p["mean"]) for p in rows}
            self.assertEqual(len(grid), len(rows))
            self.assertEqual(len(rows), r["point_count"])
            self.assertTrue(set(range(4695000000, 4705000001, 50000)) <= grid.keys())
            self.assertEqual(max(grid, key=grid.get), r["peak_hz"])
            self.assertAlmostEqual(r["mean"], grid[r["peak_hz"]], places=10)
            for p in rows:
                self.assertAlmostEqual(
                    float(p["mean"]), float(p["mean_p1"]) + float(p["mean_leak"]), places=12
                )
                # Hz × 6 microseconds × 8 phases per cycle, rounded up for [0,T).
                self.assertEqual(int(p["samples"]), (int(p["hz"]) * 48 + 999_999) // 1_000_000)

    def test_grid_audits(self):
        summary = load("summary.json")
        controls = load("peak_checks.json")
        audit = load("grid_audit.json")
        for m, r in audit.items():
            self.assertFalse(r["boundary"])
            self.assertLessEqual(
                abs(r["best_local_hz"] - summary["calibrated_" + m]["peak_hz"]), 1000
            )
        self.assertEqual(len(audit["5"]["midpoints_8"]), 200)
        self.assertLess(
            max(p["mean"] for p in audit["5"]["midpoints_8"]), summary["calibrated_5"]["mean"]
        )
        for r in controls.values():
            self.assertFalse(r["boundary"])
            self.assertEqual(max(r["samples"], key=lambda p: p["mean"])["hz"], r["maximum_hz"])
        self.assertEqual(controls["eight"]["maximum_hz"], controls["sixteen"]["maximum_hz"])

    def test_tier_frequency_and_sampling_are_identical(self):
        cases = load("tiers.json")
        self.assertEqual([x["measurement"]["dimension"] for x in cases], [153, 454, 1126])
        for case in cases:
            m = case["measurement"]
            self.assertEqual((m["hz"], m["samples"]), (4698000000, 225504))
            self.assertLess(m["norm_drift"], 1e-6)
            self.assertAlmostEqual(m["mean"], m["mean_p1"] + m["mean_leak"], places=12)
