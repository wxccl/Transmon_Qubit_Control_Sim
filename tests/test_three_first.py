import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
import three_first as t


def sample(h):
    return {key: dict(ok=True, hz=h, value=.4) for key in ("p", "v", "dip")}


class Sequence(TestCase):
    def test_independent_axes(self):
        for s in t.WINDOWS:
            tasks = t.plan(s)
            self.assertEqual(len(tasks), 21)
            self.assertTrue(all(c["ids"] == [14, 15, 16] for c in tasks))
            for axis, rows in t.js.axes(3, *s).items():
                for k, high in zip("dlkb", s):
                    wanted = list(range(high-4, high+1)) if axis in (k,"together") else [high]*5
                    self.assertEqual([r[k] for r in rows], wanted)
                self.assertTrue(all(x["dim"] < y["dim"] for x,y in zip(rows, rows[1:])))

    def test_gate_refuses_drift_and_unverified_results(self):
        vals = [sample(4698000000+i*3000) for i in range(5)]
        self.assertFalse(t.js.stats(vals)["passed"])
        vals = [sample(4698000000) for _ in range(5)]
        vals[0]["v"]["ok"] = False
        self.assertFalse(t.js.stats(vals)["passed"])

    def test_no_ladder_without_certificate(self):
        with patch.object(t.audit,"require",side_effect=ValueError), patch.object(t,"compute") as run:
            with self.assertRaises(ValueError):
                t.ladder(t.WINDOWS[0])
            run.assert_not_called()

    def test_freeze_and_four_mode_steps(self):
        s=t.WINDOWS[0]
        with TemporaryDirectory() as d, patch.object(t, "OUT", Path(d)), patch.object(t,"status"), \
                patch.object(t.audit,"require"), patch.object(t,"compute",return_value=sample(4698000000)) as solve:
            t.ladder(s)
            cases=[call.args[0] for call in solve.call_args_list]
            self.assertEqual([c["m"] for c in cases],list(range(3,8)))
            self.assertTrue(all(tuple(c[k] for k in "dlkb")==s for c in cases))
