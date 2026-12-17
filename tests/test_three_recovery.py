import ast
import inspect
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_web"))
from three_resume import js, policy, verify_policy
from steady_relaxed import relaxed_solve


class RecoveryTests(TestCase):
    def test_unchanged_operator_and_observables(self):
        # Compare both solver bodies without importing the CUDA runtime.
        source = Path(inspect.getfile(relaxed_solve)).with_name("steady_cuda.py")
        original = next(f for f in ast.parse(source.read_text(encoding="utf8")).body
                        if getattr(f, "name", None) == "gpu_solve")
        new = inspect.getsource(relaxed_solve)
        self.assertEqual(new.count("scale * 0.5 *"), 1)
        recovered = ast.parse(new.replace("scale * 0.5 *", "0.5 *")).body[0]
        self.assertEqual([ast.dump(s) for s in original.body],
                         [ast.dump(s) for s in recovered.body[2:]])

    def test_relaxation_identity(self):
        spec = policy()
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            point = base / "scans" / "test" / "4698400000_4.json"
            point.parent.mkdir(parents=True)
            js.dump(base / "relaxation.json", spec)
            row = dict(relax_code=int(spec["source"][:12], 16), relaxation=.5,
                       maxiter=spec["maxiter"], rtol=spec["rtol"])
            js.dump(point, dict(value=row))
            verify_policy(base)
            row["relax_code"] += 1
            js.dump(point, dict(value=row))
            with self.assertRaisesRegex(Exception, "unverified numerical update"):
                verify_policy(base)
