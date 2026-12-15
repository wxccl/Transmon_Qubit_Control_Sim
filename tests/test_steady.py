"""Small offline tests for the standalone periodic steady-state study."""
from pathlib import Path
import unittest
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
from check_steady import CFG, IDS, Loss, model, solve
from steady import baths
from verify_steady import direct
from threadpoolctl import threadpool_limits


class StationaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(threadpool_limits(limits=1))

    @staticmethod
    def system(**kw):
        return model.build({**CFG, **kw}, IDS[1], levels=3, total_cutoff=3)

    def test_independent_lab_propagation(self):
        r = direct(self.system(), 4698300000, Loss(), n=8, dense=True)
        self.assertLess(r["return_error"], 1e-9)
        self.assertLess(abs(r["mean"] - r["cycle_p"]), 1e-9)
        self.assertLess(abs(r["amplitude_uv"] - r["cycle_v1_uv"]), 1e-9)
        self.assertGreater(r["mean"], 0.1)
        self.assertGreater(r["min_eig"], -1e-9)
        self.assertAlmostEqual(r["mean"], r["mean_p1"] + r["leak"], places=10)

    def test_off_controls(self):
        zero = solve(self.system(drive_mhz=0), 4.698)
        self.assertLess(zero["amplitude_uv"], 1e-9)
        uncoupled = solve(self.system(gt15_mhz=0), 4.698)
        self.assertLess(abs(uncoupled["mean"]), 1e-10)
        self.assertLess(uncoupled["amplitude_uv"], 1e-9)

    def test_losses_trace_and_t2(self):
        m = self.system()
        with self.assertRaises(ValueError):
            baths(m, Loss(source_t2=120.0))
        d, _ = baths(m, Loss())
        states = m["states"]
        i, j = [int(np.flatnonzero((states == v).all(axis=1))[0]) for v in ([0, 0, 0], [0, 0, 1])]
        x = np.zeros((len(states), len(states)), complex)
        x[i, j] = 1
        self.assertAlmostEqual(d(x)[i, j].real, -1 / Loss().target_t2)
        self.assertAlmostEqual(np.trace(d(np.eye(len(x)))).real, 0.0, places=10)

    def test_per_mode_cap_inactive(self):
        a, b = [model.build(CFG, IDS[3], bus_levels=x, field_cap=2) for x in (3, 4)]
        np.testing.assert_array_equal(a["states"], b["states"])
        self.assertEqual((a["H_ghz"] - b["H_ghz"]).nnz, 0)
