"""Convergence must not be inferred from duplicated, missing or drifting cutoffs."""
import time, sys, json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
import convergence as experiment
import run_convergence as driver

try:
    import server
except ModuleNotFoundError:
    server = None


def sample(i, off=0):
    return dict(
        state="done",
        d=2 + i,
        dim=100 + i,
        ids=[15],
        result={
            "p": dict(hz=4698000000 + off, value=0.45, ok=True),
            "v": dict(hz=4700000000, value=0.25, ok=True),
            "dip": dict(hz=4698100000, value=0.005, ok=True),
        },
    )


class StudyTests(unittest.TestCase):
    def test_consecutive_steps(self):
        rows = [sample(i, i * 2500) for i in range(5)]
        self.assertEqual(experiment.judge(rows, "d")["fp"], 4)
        self.assertEqual(experiment.judge(rows[:4], "d")["fp"], 3)
        rows.append(sample(5, 20000))
        self.assertEqual(experiment.judge(rows, "d")["fp"], 1)
        self.assertEqual(experiment.judge(rows, "d")["v"], 5)
        rows[-1]["result"]["v"]["value"] = 0.26
        self.assertEqual(experiment.judge(rows, "d")["v"], 0)

    def test_gap_failure_duplicate(self):
        for fail in [dict(d=1), dict(dim=103), dict(ids=[13]), dict(state="waiting")]:
            rows = [sample(i) for i in range(5)]
            rows[-1].update(fail)
            self.assertEqual(experiment.judge(rows, "d")["p"], 0)
        rows = [sample(i) for i in range(5)]
        rows[2]["result"]["p"]["ok"] = False
        self.assertEqual(experiment.judge(rows, "d")["fp"], 1)
        self.assertEqual(experiment.judge(rows, "d")["v"], 4)

    def test_active_spaces(self):
        self.assertEqual(len(experiment.GRID), 201)
        self.assertEqual(sorted(experiment.ORDER), experiment.GRID)
        self.assertEqual(len(experiment.CASES), 58)
        for g in experiment.GROUPS.values():
            rows = [experiment.CASES[k] for k in g["keys"]]
            for a, b in zip(rows, rows[1:]):
                self.assertLess(a["dim"], b["dim"])
                self.assertTrue(set(a["ids"]) <= set(b["ids"]))
                self.assertEqual(b[g["axis"]], 1 + a[g["axis"]])
                for key in "mdlkb":
                    if key != g["axis"]:
                        self.assertEqual(a[key], b[key])
        self.assertEqual(experiment.CONFIG["f15_ghz"], 4.586)
        self.assertEqual(experiment.CONFIG["gs18_mhz"], 17.88)
        self.assertEqual(experiment.CONFIG["gt19_mhz"], 18.53)

    def test_interior_vs_band_edge(self):
        def ev(h, n):
            return dict(
                hz=h,
                mean=0.4 - ((h - 4698131415) / 1e7) ** 2,
                amplitude_uv=(h - experiment.LO) / 1e7,
                mean_p1=0.35,
                leak=0.05,
                mean_photons=0.02,
                min_eig=1.0e-8,
            )

        grid = [ev(h, 4) for h in experiment.GRID]
        peak = experiment.refine(grid, "mean", 1, ev)
        self.assertTrue(peak["ok"])
        self.assertLess(abs(peak["hz"] - 4698131415), 50)
        self.assertFalse(experiment.refine(grid, "amplitude_uv", 1, ev)["ok"])
        self.assertFalse(experiment.refine(grid, "amplitude_uv", -1, ev)["ok"])

    @unittest.skipIf(server is None, "standalone numerical package")
    def test_read_only_routes(self):
        with TemporaryDirectory() as d, patch.object(server, "STUDY", Path(d)):
            (Path(d) / "data.js").write_text("window.STUDY={};")
            client = server.app.test_client()
            with client.get("/") as root:
                self.assertIn(b"/convergence/", root.get_data())
            for path in ("/convergence/", "/convergence/data.js"):
                r = client.get(path)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers["Cache-Control"], "no-store")
                r.close()
            for path in ("/convergence/driver.log", "/convergence/points/", "/convergence/../server.py"):
                self.assertEqual(client.get(path).status_code, 404)
            self.assertEqual(client.post("/convergence/").status_code, 405)

    def test_resume_same_config_only(self):
        with TemporaryDirectory() as d, patch.object(driver, "OUT", Path(d)):
            p = driver.make_plan()
            self.assertEqual(p, driver.make_plan())
            self.assertEqual(p["deadline"] - p["start"], 86400)
            with patch.dict(experiment.CONFIG, {"drive_mhz": 44}):
                with self.assertRaises(RuntimeError):
                    driver.make_plan()
