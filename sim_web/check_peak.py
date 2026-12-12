"""Independent local frequency grids for the supplied five-mode example."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from model import build, prepare
from settings import BASE, MODES
from spectrum import measure

HERE = Path(__file__).resolve().parent


def compute(case):
    options, phases, hz = case
    cfg = {**BASE, **json.loads((HERE / "calibration.json").read_text())["parameters"]}
    m = build(cfg, MODES["5"], **options)
    spec = prepare(m, "excited")
    result = measure(m, 6000, hz, phases=phases, tight=True)
    result.update(dimension=m["dimension"], conditional_ghz=spec["target_given_source_ghz"])
    return result


def main():
    cases = [
        ("eight", {}, 8, range(4698148000, 4698161001, 500)),
        ("sixteen", {}, 16, range(4698148000, 4698161001, 500)),
        ("levels5", {"levels": 5}, 8, range(4698135000, 4698175001, 5000)),
        ("joint5", {"total_cutoff": 5}, 8, range(4698035000, 4698175001, 5000)),
        ("photons3", {"field_cap": 3}, 8, range(4698035000, 4698175001, 5000)),
        ("mesh2048", {"n_cells": 2048}, 8, range(4698135000, 4698175001, 5000)),
    ]
    report = {}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for name, options, phases, grid in cases:
            points = list(pool.map(compute, [(options, phases, hz) for hz in grid]))
            best = max(points, key=lambda p: p["mean"])
            if grid.step > 500 and best not in (points[0], points[-1]):
                finer = range(best["hz"] - grid.step, best["hz"] + grid.step + 1, 1000)
                points.extend(
                    pool.map(compute, [(options, phases, f) for f in finer if f not in grid])
                )
                points.sort(key=lambda p: p["hz"])
                best = max(points, key=lambda p: p["mean"])
            report[name] = dict(
                options=options,
                phase_count=phases,
                samples=points,
                maximum_hz=best["hz"],
                boundary=best in (points[0], points[-1]),
            )
            print(name, best, report[name]["boundary"], flush=True)
            out = HERE.parent / "examples" / "peak_checks.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
