from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
from three_counts import counts, BASE, js
from three_resume import comparisons


def sample(spec, h=4698000000):
    return dict({k: dict(hz=h,value=.2,ok=True) for k, _, _ in js.METRICS},
                dim=js.case(3,*spec)["dim"])


class CountTests(TestCase):
    def test_effective(self):
        data = {tuple(c[k] for k in "dlkb"):dict(dim=c["dim"]) for c in comparisons()}
        for s in data:
            data[s]=sample(s)
        self.assertEqual(len(data),5)
        self.assertEqual([v["longest"] for v in counts(data,BASE).values()], [1]*4)
        s=(5,7,7,5)
        data[s]=sample(s)
        self.assertEqual(counts(data)["L"]["longest"],1)

    def test_no_stitching(self):
        data={}
        for k in (6,7,8,9,11):
            s=(5,6,k,5)
            data[s]=sample(s,4698000000+4000*k)
        # Three individually small increments together span 12 kHz.
        self.assertEqual(counts(data)["K"]["longest"],2)
        self.assertEqual(counts(data,(4,6,7,5))["K"]["longest"],0)
        self.assertEqual(counts(data,(5,6,11,5))["K"]["longest"],0)
