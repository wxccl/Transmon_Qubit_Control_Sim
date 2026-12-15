"""Regression tests for explicit-mode selection, acceptance and periodic cache isolation."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
import convergence as cv
import joint_scan as js
import joint_accept as accept
import joint_probe
import point_store as store
import steady, model
from verify_resolution import compare
from calibrate import calibration_report
from settings import BASE


class Verified(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(js, "D", Path(tmp.name))
        p.start()
        self.addCleanup(p.stop)
        self.a = js.case(2, 3, 3, 2, 2)
        self.b = dict(self.a, ids=[15, 25])
        self.h = 4698000000

    def test_explicit_ids_survive_default_cache(self):
        for c in (self.a, self.b, self.a, joint_probe.config()):
            self.assertEqual(js.get_model(c)["metadata"]["mode_indices"], c["ids"])
        m = js.get_model(self.b)
        self.assertEqual(m["metadata"]["frequencies_ghz"], [4.586, 7.5878])
        self.assertEqual(m["metadata"]["target_g_mhz"], [-14.0, -25.49])
        self.assertIsNot(js.get_model(self.b, dict(js.CONFIG, drive_mhz=44)), m)
        for c in (
            dict(self.a, ids=[15, 15]),
            dict(self.a, ids=[15]),
            dict(self.a, dim=14),
            dict(self.a, ids=[15, 26]),
        ):
            with self.assertRaises(ValueError):
                js.get_model(c)

    def test_wrong_same_dimension_file_rejected_including_optimized_python(self):
        js.bind(self.a)
        ref = js.point(self.a, self.h, 8, "cpu")
        self.assertEqual(ref, js.point(self.a, self.h, 8, "cpu"))
        with self.assertRaises(ValueError):
            js.point(self.b, self.h, 8, "cpu")
        with self.assertRaises(ValueError):
            js.bind(self.b)
        with patch.dict(js.CONFIG, drive_mhz=44.0):
            with self.assertRaises(ValueError):
                js.point(self.a, self.h, 8, "cpu")
        f = js.root(self.a) / f"{self.h}_8.json"
        damaged = js.read(f)
        damaged["value"]["amplitude_uv"] += 0.01
        js.dump(f, damaged)
        with self.assertRaises(ValueError):
            js.point(self.a, self.h, 8, "cpu")
        js.dump(f, ref)
        with self.assertRaises(ValueError):
            js.point(self.a, self.h, 8, "cpu")

    def test_loss_and_engine(self):
        def key(loss=steady.Loss(), gpu=False):
            return store.identity(self.a, js.CONFIG, loss, self.h, 4, gpu)

        self.assertNotEqual(key(), key(steady.Loss(equal_q=False)))
        self.assertNotEqual(key(), key(gpu=True))

    def test_phase_and_memory(self):
        for bad in (0.4, float("nan")):
            with self.assertRaises(ValueError):
                steady.validate_periodic(dict(phase_rad=bad), 4.698, 8)
        with patch(
            "point_store.psutil.virtual_memory", return_value=SimpleNamespace(total=100, available=30)
        ):
            with self.assertRaises(MemoryError):
                store.memory_guard(self.a, 4)

    def test_fit_is_separate_and_02_not_forced(self):
        before = BASE.copy()
        s = calibration_report(BASE, True)
        self.assertEqual(BASE, before)
        self.assertIn("02", s["ambiguous"])
        self.assertNotIn("target_alpha_mhz", s["fitted"])
        self.assertLess(abs(s["residuals_mhz"]["source_alpha_mhz"]), 1.0e-5)
        self.assertAlmostEqual(s["parameters"]["source_alpha_mhz"], -231.671416, places=5)

    @staticmethod
    def synthetic(h, n, shift=0):
        x = (h - 4698111415 - (shift if n == 16 else 0)) / 1e6
        return dict(
            hz=h,
            n=n,
            mean=0.4 - 0.001 * x * x,
            amplitude_uv=1.0 + 0.1 * x - 0.005 * x**3,
            mean_p1=0.35,
            leak=0.05,
            mean_photons=0.03,
            min_eig=0.0,
        )

    def test_relocalize_fine_mesh(self):
        self.assertTrue(compare(self.synthetic)["p"]["compatible"])
        ev = lambda h, n: self.synthetic(h, n, shift=2500)
        grid = [ev(h, 4) for h in cv.GRID]
        r = cv.refine(grid, "mean", 1, ev)
        self.assertGreater(abs(r["phase16_hz"] - r["hz"]), 1000)
        self.assertFalse(r["ok"])

    def test_deep_minimum_on_both_meshes(self):
        # A steep cancellation close to zero is particularly sensitive to rounding.
        center = 4695777493
        visited = set()

        def ev(h, n):
            visited.add((h, n))
            return dict(self.synthetic(h, n), amplitude_uv=(2.1e-10 + ((h - center) * 3e-8) ** 2) ** 0.5)

        row = compare(ev)["dip"]
        self.assertTrue(row["compatible"])
        for result in (row["old"], row["fine"]):
            self.assertEqual(result["hz"], center)
            self.assertEqual(result["phase16_hz"], center)
        for n in (8, 16):
            for shift in (-1, 0, 1):
                self.assertIn((center + shift, n), visited)

    def test_api_separates_calibrations(self):
        import server

        with server.app.test_client() as client:
            data = client.get("/api/settings").get_json()
            self.assertIn("02", data["source_calibration"]["ambiguous"])
            self.assertNotIn("target_alpha_mhz", data["source_calibration"]["fitted"])
            for url in ("/convergence/", "/assets/joint_20261215.html", "/assets/verified_peaks.pdf"):
                with client.get(url) as response:
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.data)

    def test_static_control_and_worker_memory(self):
        import joint_static

        self.assertEqual(len(set(joint_static.order)), 21)
        self.assertEqual(sorted(joint_static.order), list(range(5, 26)))
        q = joint_static.static(1)
        self.assertEqual(q["ids"], [15])
        self.assertAlmostEqual(q["mid_hz"] / 1e6, 4698.715694, places=4)
        with patch(
            "point_store.psutil.virtual_memory",
            return_value=SimpleNamespace(total=10 * 2**30, available=4 * 2**30),
        ):
            store.memory_guard(self.a, 4)
            with self.assertRaises(MemoryError):
                store.memory_guard(self.a, 4, workers=4)

    def test_replay_and_tamper(self):
        # Tiny, genuine driven model. Keep this test fast with a shorter local grid.
        c = js.case(1, 2, 2, 2, 1)
        with patch.object(js, "GRID", list(range(4695000000, 4705000001, 500000))):
            js.bind(c)
            js.finish(c)
            stats = accept.replay(c)
            self.assertGreater(stats["n"], len(js.GRID))
            f = js.root(c) / "result.json"
            data = js.read(f)
            data["value"]["p"]["hz"] += 1
            js.dump(f, data)
            with self.assertRaises(ValueError):
                accept.replay(c)
