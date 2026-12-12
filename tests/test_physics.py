"""Small offline regression tests, including an independent time-domain integration."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parents[1] / "sim_web"
sys.path.insert(0, str(HERE))
import model, paper_check, propagate, sampling, settings, spectrum, server
from unittest.mock import patch
from zipfile import ZipFile
from io import BytesIO

CAL = json.loads((HERE / "calibration.json").read_text(encoding="utf8"))
CONFIG = {**settings.BASE, **CAL["parameters"], "drive_mhz": 45.0, "phase_deg": 0.0}


def payload():
    return {
        "simulation": settings.DEFAULT.copy(),
        "device": {**{f["key"]: f["value"] for f in settings.FIELDS}, **CAL["parameters"]},
    }


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(threadpool_limits(limits=1))

    def test_table_conventions_and_counter_rotating(self):
        m = model.build(CONFIG, settings.MODES["5"])

        def idx(s, t, mode=None):
            a = np.zeros(7, np.int8)
            a[0] = s
            a[-1] = t
            if mode is not None:
                a[mode - 11] = 1
            return m["index"][a.tobytes()]

        h = m["H_ghz"]
        for j, n in enumerate(range(12, 17)):
            gs, gt = paper_check.TABLE_GS[j] * 0.001, (-1) ** n * paper_check.TABLE_GT[j] * 0.001
            self.assertAlmostEqual(h[idx(0, 0, n), idx(0, 0, n)], paper_check.TABLE_F[j])
            self.assertAlmostEqual(h[idx(1, 0, n), idx(0, 0)], gs)
            self.assertAlmostEqual(h[idx(0, 1, n), idx(0, 0)], gt)
            self.assertAlmostEqual(h[idx(1, 0), idx(0, 0, n)], gs)
            self.assertAlmostEqual(h[idx(0, 1), idx(0, 0, n)], gt)
            self.assertAlmostEqual(h[idx(2, 0), idx(1, 0, n)], gs * np.sqrt(2))
        self.assertEqual(h[idx(1, 0), idx(0, 1)], 0)
        self.assertAlmostEqual(h[idx(2, 0), idx(2, 0)] - 2 * h[idx(1, 0), idx(1, 0)], -0.237)
        self.assertAlmostEqual(h[idx(0, 2), idx(0, 2)] - 2 * h[idx(0, 1), idx(0, 1)], -0.226)
        a = m["drive_cos_ghz"].tocoo()
        np.testing.assert_array_equal(m["states"][a.row, 1:], m["states"][a.col, 1:])
        self.assertAlmostEqual(m["drive_cos_ghz"][idx(1, 0), idx(0, 0)], 0.045)
        self.assertAlmostEqual(m["target_voltage_v"][idx(0, 1), idx(0, 0)], 4.36e-6)
        # Exchange is allowed even when naively multiplying projected Xs loses the edge.
        m = model.build(CONFIG, [15], total_cutoff=1)
        i, j = [m["index"][np.array(x, np.int8).tobytes()] for x in [[1, 0, 0], [0, 1, 0]]]
        self.assertAlmostEqual(m["H_ghz"][i, j], 0.0149)

    def test_all_three_truncation_presets(self):
        for values, size in zip(settings.PRESETS.values(), [153, 454, 1126]):
            d = payload()
            d["simulation"].update(dict(zip(["levels", "mode_states", "joint", "photons"], values)))
            cfg = settings.validate(d)
            self.assertEqual(cfg, CONFIG)
            from basis import dimension

            self.assertEqual(dimension(5, *values), size)
        d["simulation"]["modes"] = ["7"]
        with self.assertRaises(ValueError):
            settings.validate(d)

    def test_static_anchor(self):
        m = model.build(CONFIG, settings.MODES["5"])
        self.assertEqual(m["dimension"], 153)
        for op in ("H_ghz", "drive_cos_ghz", "target_voltage_v"):
            a = m[op].toarray()
            np.testing.assert_allclose(a, a.conj().T, rtol=0, atol=1e-13)
        r = model.prepare(m, "excited")
        np.testing.assert_allclose(
            [r["source_ghz"], r["target_ghz"]], [4.743, 4.698], rtol=0, atol=5e-8
        )
        self.assertGreater(r["overlaps"]["10"], 0.9)
        reference = paper_check.spectrum(
            np.array([CONFIG["source_bare_ghz"], CONFIG["target_bare_ghz"]])
        )
        self.assertAlmostEqual(
            r["target_given_source_ghz"], reference["target_given_source_ghz"], places=11
        )
        self.assertAlmostEqual(r["conditional_shift_khz"], 162.224, places=3)
        self.assertFalse(m["metadata"]["coupling_and_drive_RWA"])
        s = np.zeros(7, np.int8)
        ground = m["index"][s.tobytes()]
        s[0] = s[1] = 1
        self.assertGreater(abs(m["H_ghz"][m["index"][s.tobytes()], ground]), 0.001)

    def test_paper_eq1_as_bare(self):
        out = paper_check.spectrum(paper_check.TARGET)
        self.assertAlmostEqual(out["dressed_target_ghz"], 4.698905436, places=7)

    def test_sampling(self):
        self.assertEqual(sum(sampling.phase_counts(4.698)), 225504)
        self.assertEqual(sum(sampling.phase_counts(4.698154634)), 225512)
        self.assertEqual(sum(sampling.phase_counts(4.698154634, 6000, 16)), 451023)
        with self.assertRaises(ValueError):
            sampling.frequency_hz(4.6980000001)

    def test_drive_and_voltage(self):
        for deg, label in ((0, "excited"), (53, "ground"), (-90, "excited")):
            with self.subTest(phase=deg, initial=label):
                self.compare_direct(deg, label)

    def compare_direct(self, deg, label):
        args = dict(levels=3, bus_levels=2, total_cutoff=3, field_cap=1)
        m = model.build({**CONFIG, "phase_deg": deg}, settings.MODES["3"], **args)
        m2 = model.build(
            {**CONFIG, "drive_mhz": CONFIG["drive_mhz"] * 2, "target_zpf_uv": 8.72},
            settings.MODES["3"],
            **args,
        )
        np.testing.assert_array_equal(m2["H_ghz"].toarray(), m["H_ghz"].toarray())
        np.testing.assert_allclose(
            m2["drive_cos_ghz"].toarray(), 2 * m["drive_cos_ghz"].toarray(), atol=1e-15
        )
        np.testing.assert_allclose(
            m2["target_voltage_v"].toarray(), 2 * m["target_voltage_v"].toarray(), atol=1e-20
        )
        model.prepare(m, label)
        fd = 4.698154634
        # Independent direct integration including absolute H, not shifted by E_initial.
        with tempfile.TemporaryDirectory() as folder:
            rec = propagate.run(
                fd, m, stop_ns=3.0, front_ns=1, front_step_ns=0.01, result_dir=folder, verbose=False
            )
            with np.load(rec["trajectory_file"]) as z:
                t = z["times_ns"]
                omega = 2 * np.pi * fd

                def rhs(x, state):
                    return (
                        -2j
                        * np.pi
                        * (
                            m["H_ghz"] @ state
                            + np.cos(omega * x + np.deg2rad(deg)) * (m["drive_cos_ghz"] @ state)
                        )
                    )

                sol = solve_ivp(
                    rhs,
                    (0.0, 3.0),
                    m["initial_state"],
                    method="DOP853",
                    t_eval=t,
                    rtol=3e-13,
                    atol=1e-15,
                    max_step=0.0015,
                )
                self.assertTrue(sol.success)
                pe = (m["states"][:, -1] > 0) @ (abs(sol.y) ** 2)
                voltage = np.sum(sol.y.conj() * (m["target_voltage_v"] @ sol.y), axis=0).real
                np.testing.assert_allclose(z["target_Pexc"], pe, atol=2e-12, rtol=0)
                leakage = (m["states"][:, -1] >= 2) @ (abs(sol.y) ** 2)
                np.testing.assert_allclose(z["target_leak"], leakage, atol=2e-12, rtol=0)
                np.testing.assert_allclose(
                    z["target_P1"] + z["target_leak"], pe, atol=2e-12, rtol=0
                )
                np.testing.assert_allclose(z["target_voltage_v"], voltage, rtol=0, atol=2e-16)
                self.assertAlmostEqual(rec["target_Pexc_on_mean"], np.mean(pe), places=11)
                self.assertAlmostEqual(
                    rec["mean_observables"]["target_voltage_v"], np.mean(voltage), delta=2e-16
                )
                self.assertLess(rec["front_check"]["state_error_vs_periodic"], 1e-9)
                self.assertAlmostEqual(
                    z["front_delta_target_voltage_v"][0],
                    0.0,
                    delta=1e-19,
                )

    def test_integer_frequencies_and_disconnected_target(self):
        data = payload()
        for i, n in enumerate(settings.MODES["3"]):
            data["device"][f"f{n}_ghz"] = 3 + i
            data["device"][f"gt{n}_mhz"] = 0
        m = model.build(settings.validate(data), settings.MODES["3"])
        model.prepare(m, "excited")
        rec = spectrum.measure(m, 6000, 4698000000)
        self.assertLess(abs(rec["mean"]), 1e-12)

    def test_zero_drive(self):
        m = model.build({**CONFIG, "drive_mhz": 0}, settings.MODES["3"], levels=2)
        model.prepare(m, "ground")
        with tempfile.TemporaryDirectory() as folder:
            r = propagate.run(4.698, m, stop_ns=5.0, front_ns=0.5, result_dir=folder, verbose=False)
            with np.load(r["trajectory_file"]) as z:
                self.assertLess(np.max(abs(z["front_delta_target_Pexc"])), 1e-13)
                self.assertLess(np.max(abs(z["front_delta_target_voltage_v"])), 1e-16)

    def test_recomputed_peak_and_failures(self):
        start = 4697000000
        peak = start + 456789

        def scan(f):
            return spectrum.refine(
                start,
                start + 1000000,
                50000,
                6000,
                lambda fs: [{"hz": x, "mean": f(x)} for x in fs],
            )

        out = scan(lambda x: 0.5 - ((x - peak) / 1e6) ** 2)
        self.assertEqual(out["peak_hz"], peak)
        self.assertIn(peak, [p["hz"] for p in out["points"]])
        self.assertEqual(scan(lambda x: 1.0)["status"], "flat")
        self.assertIsNone(scan(lambda x: x / 1e10)["peak_hz"])

    def test_web_inputs(self):
        cfg = settings.validate(payload())
        self.assertEqual(cfg["source_bare_ghz"], CONFIG["source_bare_ghz"])
        with server.app.test_client() as client:
            self.assertEqual(client.get("/api/settings").status_code, 200)
            for key, val in [
                ("step", 41),
                ("drive_mhz", float("nan")),
                ("phase_deg", 361),
                ("charge", 2),
                ("cells", 512),
                ("modes", ["5", "5"]),
                ("frequency", 4.6980000001),
            ]:
                data = payload()
                data["simulation"][key] = val
                self.assertEqual(client.post("/api/runs", json=data).status_code, 400)
            self.assertEqual(
                client.post(
                    "/api/runs", json=payload(), headers={"Origin": "https://example.com"}
                ).status_code,
                403,
            )

    def test_live_worker_to_zip(self):
        data = payload()
        data["simulation"].update(
            modes=["3"],
            levels=2,
            mode_states=2,
            joint=2,
            photons=1,
            duration=0.01,
            start=4.6979,
            end=4.6981,
            step=50,
            drive_mhz=0,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            server, "RUNS", Path(tmp)
        ), server.app.test_client() as client:
            answer = client.post("/api/runs", json=data)
            self.assertEqual(answer.status_code, 202)
            path = "/api/runs/" + answer.json["id"] + "/"
            self.assertEqual(server.active.wait(timeout=90), 0)
            self.assertEqual(client.get(path + "status").json["state"], "done")
            with client.get(path + "result") as response:
                entry = response.json["models"][0]
                self.assertEqual(entry["spectrum"]["status"], "flat")
                self.assertEqual(len(entry["front_time"]), 401)
                self.assertEqual(response.json["version"], "duffing-v3")
                np.testing.assert_allclose(entry["probability"], entry["first"], atol=1e-10)
                self.assertEqual(max(entry["leakage"]), 0)
            with client.get(path + "download") as response, ZipFile(BytesIO(response.data)) as z:
                self.assertIsNone(z.testzip())
                self.assertTrue(
                    {"spectrum3.csv", "front3.csv", "time3.csv", "input.json", "result.json"}
                    <= set(z.namelist())
                )
                self.assertEqual(
                    json.loads(z.read("circuit.json"))["evolution_frequencies_GHz"]["3"], 4.698
                )


if __name__ == "__main__":
    unittest.main()
