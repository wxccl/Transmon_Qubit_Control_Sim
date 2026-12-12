"""Recompute the example spectra, or export a completed set of the three runs."""
import argparse
from pathlib import Path
import json
import shutil
import uuid
import settings
from solve import simulate

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "examples"
SCENARIOS = [
    ("calibrated", ["5", "3", "7"], "excited"),
    ("original", ["5"], "excited"),
    ("ground", ["5"], "ground"),
]


def scenario(key, modes, initial):
    device = {f["key"]: f["value"] for f in settings.FIELDS}
    if key != "original":
        device.update(json.loads((HERE / "calibration.json").read_text())["parameters"])
    return {"simulation": dict(settings.DEFAULT, modes=modes, initial=initial), "device": device}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", nargs=3, metavar=("CALIBRATED", "ORIGINAL", "GROUND"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    results = {}
    for i, (key, modes, initial) in enumerate(SCENARIOS):
        payload = scenario(key, modes, initial)
        if args.from_runs:
            rid = uuid.UUID(args.from_runs[i]).hex
            folder = settings.RUNS / rid
        else:
            folder = settings.RUNS / uuid.uuid4().hex
            folder.mkdir(parents=True)
            print(key, folder.name, flush=True)
            (folder / "input.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
            simulate(folder)
        report = json.loads((folder / "result.json").read_text(encoding="utf8"))
        if (
            report["version"] != settings.VERSION
            or report["input"] != payload
            or [m["model"] for m in report["models"]] != modes
        ):
            raise ValueError(f"Incorrect configuration for {key}")
        for rec in report["models"]:
            tag = key + "_" + rec["model"]
            sp = rec["spectrum"]
            if sp["status"] != "localized" or sp["peak_hz"] != round(rec["frequency"] * 1e9):
                raise ValueError(f"Unresolved maximum for {tag}")
            results[tag] = {
                k: rec[k]
                for k in (
                    "dimension",
                    "static",
                    "mean",
                    "mean_p1",
                    "mean_leak",
                    "count",
                    "overlap",
                    "norm_error",
                    "front_agreement",
                    "peak_voltage",
                )
            }
            results[tag].update({k: v for k, v in sp.items() if k != "points"})
            results[tag].update(
                point_count=len(sp["points"]), initial=initial, peak_voltage_unit="uV"
            )
            shutil.copyfile(folder / ("spectrum" + rec["model"] + ".csv"), OUT / (tag + ".csv"))
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
