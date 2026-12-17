"""Publish only verified three-mode data and a separately marked partial grid."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import three_counts
from three_summary import HEADER, rows, js, OUT


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def export(work):
    # Never read the worker's transient status or copy its log/lock files.
    data = work / "runs" / OUT.name
    data.mkdir(parents=True)
    def copy(p):
        dest = data / p.relative_to(OUT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(p.read_bytes())

    for mask in ("protocol.json", "campaign.json", "relaxation.json", "relax_test.json",
                 "window_*.json", "ladder.json", "studies/*/validated.json"):
        for path in OUT.glob(mask):
            copy(path)
    js.D = data
    partial = []
    for basis in sorted(OUT.glob("scans/*/basis.json")):
        copy(basis)
        case = js.read(basis)
        js.expect(case == js.case(*(case[k] for k in "mdlkb")), "invalid basis")
        js.expect(js.root(case).name == basis.parent.name, "wrong case")
        result = basis.with_name("result.json")
        complete = result.exists()
        points = sorted(basis.parent.glob("[0-9]*_*.json"))
        for path in points:
            copy(path)
        if complete:
            copy(result)
        else:
            for path in points:
                h, n = map(int, path.stem.split("_"))
                r = js.load_point(case, h, n)
                js.expect(r["coherent_residual"] < 2e-9, "propagation check")
            missing = [h for h in js.GRID if not (js.root(case) / f"{h}_4.json").exists()]
            partial.append(dict(case=case, grid_done=len(js.GRID)-len(missing),
                                grid_required=len(js.GRID), solves=len(points), missing_Hz=missing))
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    table = list(rows(data))
    counts = three_counts.result(data)
    with (work / "three_first.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(table)
    save(work / "three_counts.json", counts)
    summary = dict(snapshot=stamp, complete_three_mode=counts["complete_scans"],
                   replayed_solves=sum(r[8] for r in table), incomplete_excluded=partial)
    save(work / "three_progress.json", summary)
    # Preserve the exact bytes of hash-bound files, even on automatic CRLF checkouts.
    code = work / "sim_web"
    code.mkdir()
    names = set(js.physics()["hashes"]) | set(js.read(data / "campaign.json")["code"])
    names.update(("three_resume.py", "three_summary.py", "three_counts.py", "three_snapshot.py",
                  "steady_relaxed.py", "settings.py", "device.json", "calibration.json", "reproduce.py", "solve.py"))
    for name in names:
        (code / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(work / "SHA256.json", {p.relative_to(work).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(work.rglob("*")) if p.is_file()})
    print(stamp, len(table), summary["replayed_solves"], [(s["case"]["tag"],s["grid_done"]) for s in partial])


def main():
    folder = js.ROOT / "examples" / "revision"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp) / "snapshot"
        export(work)
        archive = Path(tmp) / "three_mode_snapshot.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(work).as_posix())
        with zipfile.ZipFile(archive) as z:
            js.expect(z.testzip() is None, "corrupt archive")
        for name in ("three_first.csv", "three_counts.json", "three_progress.json"):
            (work / name).replace(folder / name)
        archive.replace(folder / archive.name)


if __name__ == "__main__":
    main()
