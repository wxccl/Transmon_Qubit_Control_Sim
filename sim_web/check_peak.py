"""Independent local frequency grids for the supplied five-mode example."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from model import build, prepare
from settings import BASE, MODES, DEFAULT, PRESETS
from spectrum import measure

HERE = Path(__file__).resolve().parent


def compute(case):
    options, phases, hz = case
    cfg = {
        **BASE,
        "drive_mhz": DEFAULT["drive_mhz"],
        "phase_deg": DEFAULT["phase_deg"],
        **json.loads((HERE / "calibration.json").read_text())["parameters"],
    }
    m = build(cfg, MODES["5"], **options)
    spec = prepare(m, "excited")
    result = measure(m, 6000, hz, phases=phases, tight=True)
    result.update(dimension=m["dimension"], conditional_ghz=spec["target_given_source_ghz"])
    return result


def main():
    center = json.loads((HERE.parent / "examples" / "summary.json").read_text())["calibrated_5"][
        "peak_hz"
    ]
    center = round(center / 500) * 500
    narrow = range(center - 6000, center + 6001, 500)
    wide = range(center - 120000, center + 120001, 10000)
    cases = [
        ("eight", {}, 8, narrow),
        ("sixteen", {}, 16, narrow),
        ("levels5", {"levels": 5}, 8, wide),
        ("joint5", {"total_cutoff": 5}, 8, wide),
        ("photons3", {"field_cap": 3}, 8, wide),
        ("higher", dict(levels=5, bus_levels=4, total_cutoff=5, field_cap=3), 8, wide),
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

    # Same drive, duration, basis parameters and calibrated bare frequencies.
    # A comparison at one fixed frequency is not a proof of peak convergence.
    by_tier = []
    for tier, settings in PRESETS.items():
        options = dict(zip(("levels", "bus_levels", "total_cutoff", "field_cap"), settings))
        value = compute((options, 8, 4698000000))
        print(tier, value, flush=True)
        by_tier.append(dict(tier=tier, options=options, measurement=value))
    (HERE.parent / "examples" / "tiers.json").write_text(
        json.dumps(by_tier, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
