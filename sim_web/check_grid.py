"""Complement the 50 kHz scan by a half-step grid, then audit peaks at 16 phases."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import json

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from model import build, prepare
from settings import BASE, MODES, DEFAULT, PRESETS
from spectrum import measure, initialize, evaluate

HERE = Path(__file__).resolve().parent
local_model = None


def start(model):
    global local_model
    local_model = model
    initialize(model, 6000)


def check(hz):
    return measure(local_model, 6000, hz, phases=16, tight=True)


def main():
    # Centers rounded from the baseline runs. No stored probabilities are used.
    summary = json.loads((HERE.parent / "examples" / "summary.json").read_text())
    centers = {m: round(summary["calibrated_" + m]["peak_hz"] / 1000) * 1000 for m in MODES}
    cfg = {
        **BASE,
        "drive_mhz": DEFAULT["drive_mhz"],
        "phase_deg": DEFAULT["phase_deg"],
        **json.loads((HERE / "calibration.json").read_text())["parameters"],
    }
    out = HERE.parent / "examples" / "grid_audit.json"
    out.parent.mkdir(exist_ok=True)
    report = {}
    for key, center in centers.items():
        model = build(cfg, MODES[key])
        prepare(model, "excited")
        with ProcessPoolExecutor(
            max_workers=min(4, os.cpu_count() or 1), initializer=start, initargs=(model,)
        ) as pool:
            points = (
                list(pool.map(evaluate, range(4695025000, 4705000000, 50000))) if key == "5" else []
            )
            local = list(pool.map(check, range(center - 8000, center + 8001, 1000)))
        peak = max(local, key=lambda p: p["mean"])
        report[key] = {
            "midpoints_8": points,
            "near_peak_16": local,
            "best_local_hz": peak["hz"],
            "boundary": peak in (local[0], local[-1]),
        }
        print(
            key,
            peak,
            report[key]["boundary"],
            max((p["mean"] for p in points), default=None),
            flush=True,
        )
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
