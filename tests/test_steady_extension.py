"""Extension invariants. No accelerator or existing result tree required."""
import unittest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
from convergence import GROUPS, CASES, CONFIG, GRID, ORDER, LIMITS
from extend_convergence import EXTRA, GROUPS2, DEVICE, NEW_ORDER
from verify_resolution import ALL, NEW


class Scope(unittest.TestCase):
    def test_shared_and_new(self):
        self.assertEqual(len(EXTRA), 5)
        self.assertEqual(len(CASES | EXTRA), 63)
        self.assertEqual(len(set(NEW_ORDER)), 21)
        self.assertEqual(set(NEW_ORDER), set(range(5, 26)))
        for k, v in CONFIG.items():
            self.assertEqual(DEVICE[k], v)
        for key, g in GROUPS2.items():
            original = GROUPS[key]["keys"]
            self.assertEqual(original, g["keys"][: len(original)])
            rows = [(CASES | EXTRA)[t] for t in g["keys"]]
            for a, b in zip(rows, rows[1:]):
                self.assertGreater(b["dim"], a["dim"])
                self.assertTrue(set(a["ids"]).issubset(b["ids"]))
                for k in "mdlkb":
                    self.assertEqual(b[k], a[k] + int(k == g["axis"]))
        self.assertEqual(max(r["dim"] for r in EXTRA.values()), 1609)
        self.assertEqual(len(GROUPS2["levels"]["keys"]), 8)
        self.assertAlmostEqual(DEVICE["gt25_mhz"], 25.49)
        self.assertEqual(LIMITS["fp"], 10000)

    def test_refinement(self):
        self.assertEqual(ALL[::2], GRID)
        self.assertEqual(NEW, ALL[1::2])
        self.assertEqual(len(NEW), 200)
        self.assertEqual(set(GRID), set(ORDER))
        self.assertEqual(set(b - a for a, b in zip(ALL, ALL[1:])), {25000})
