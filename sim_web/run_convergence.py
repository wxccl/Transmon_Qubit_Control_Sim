"""One resumable, time-bounded production campaign. No scheduler or remote writes."""
from convergence import (
    CASES,
    checked_point,
    store,
    Loss,
    GRID,
    ORDER,
    GROUPS,
    OUT,
    ROOT,
    CONFIG,
    LO,
    HI,
    STEP,
    LIMITS,
    job,
    plan,
    case_dir,
    dump,
    atomic,
    read,
    check,
    sha,
    judge,
)
import os, sys, time, json, csv, io, traceback, zipfile, threading, multiprocessing as mp
from datetime import datetime, timezone
from contextlib import contextmanager
from collections import deque


def write_csv(name, rows):
    if not rows:
        return
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
    atomic(OUT / name, "\ufeff" + s.getvalue())


@contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "campaign.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def make_plan():
    p = plan()
    protocol = OUT / "protocol.json"
    if protocol.exists():
        existing = read(protocol)
        if existing["plan"] != p:
            raise RuntimeError("Code or protocol changed. Refusing to mix runs.")
        return existing
    ts = time.time()
    obj = dict(start=ts, deadline=ts + p["budget_s"], plan=p)
    dump(protocol, obj)
    return obj


def restore():
    rows = {}
    for tag, spec in CASES.items():
        path = case_dir(tag)
        row = dict(**spec, state="waiting", points={}, extra=0)
        rows[tag] = row
        for f in path.glob("[0-9]*_*.json"):
            h, n = map(int, f.stem.split("_"))
            r = checked_point(f, spec, h, n)
            if n == 4 and h in GRID:
                row["points"][h] = r
            else:
                row["extra"] += 1
        if (path / "summary.json").exists() and len(row["points"]) == len(GRID):
            key = store.identity(spec, CONFIG, Loss(), GRID[0], 4)
            row.update(result=store.unwrap(read(path / "summary.json"), key), state="done")
    return rows


def publish(rows, p, phase, workers, active, notes=""):
    meta = dict(
        start=p["start"],
        deadline=p["deadline"],
        updated=time.time(),
        phase=phase,
        workers=workers,
        active=active,
        pid=os.getpid(),
        groups=GROUPS,
        limits=LIMITS,
        notes=notes,
        device=CONFIG,
        loss=p["plan"]["loss"],
        grid=[LO, HI, STEP],
        cases={},
        judgement={},
    )
    summary = []
    for key, row in rows.items():
        pts = row["points"]
        meta["cases"][key] = {k: v for k, v in row.items() if k not in ["points", "exception"]}
        meta["cases"][key]["grid"] = [[h, pts[h]["mean"], pts[h]["amplitude_uv"]] for h in sorted(pts)]
        result = row.get("result", {})
        out = dict(
            tag=key,
            state=row["state"],
            regular=len(pts),
            additional=row["extra"],
            dim=row["dim"],
            modes=" ".join(map(str, row["ids"])),
            levels=row["d"],
            states=row["l"],
            joint=row["k"],
            photons=row["b"],
            static_target_GHz=result.get("static", {}).get("target_ghz"),
        )
        for field in ("p", "v", "dip"):
            for subkey in ("hz", "value", "ok", "stability_hz", "mesh_delta", "mean", "v", "p1", "leak"):
                out[field + "_" + subkey] = result.get(field, {}).get(subkey)
        summary.append(out)
    for key, g in GROUPS.items():
        ordered = [rows[t] for t in g["keys"]]
        count = 0
        for r in ordered:
            if r["state"] != "done":
                break
            count += 1
        steps = judge(ordered[:count], g["axis"])
        meta["judgement"][key] = dict(
            count=count,
            steps=steps,
            full=count == len(ordered),
            passed=count == len(ordered) and min(steps.values()) >= 4,
        )
    write_csv("summary.csv", summary)
    dump(OUT / "progress.json", meta)
    atomic(
        OUT / "data.js",
        "window.STUDY="
        + json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + ";\n",
    )
    template = ROOT / "sim_web" / "static" / "convergence.html"
    if template.is_file():
        atomic(OUT / "index.html", template.read_text(encoding="utf8"))


def export(rows):
    points = []
    for tag, row in rows.items():
        for f in sorted(case_dir(tag).glob("[0-9]*_*.json")):
            h, n = map(int, f.stem.split("_"))
            r = checked_point(f, row, h, n)
            points.append({"tag": tag, "regular": n == 4 and h in GRID, **r})
    write_csv("observations.csv", points)
    if not (OUT / "index.html").exists():
        return
    with zipfile.ZipFile(OUT / "archive.tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for name in [
            "index.html",
            "data.js",
            "summary.csv",
            "observations.csv",
            "progress.json",
            "protocol.json",
        ]:
            if (OUT / name).exists():
                z.write(OUT / name, name)
        for name, digest in plan()["sha256"].items():
            f = ROOT / "sim_web" / name
            if sha(f.read_bytes()) == digest:
                z.write(f, "sim_web/" + name)
        for name in [
            "reproduce.py",
            "solve.py",
            "verify_steady.py",
            "sampling.py",
            "propagate.py",
            "spectrum.py",
            "static/convergence.html",
        ]:
            z.write(ROOT / "sim_web" / name, "sim_web/" + name)
        for name in [
            "requirements.txt",
            "STEADY_NOTES.md",
            "tests/test_convergence.py",
            "tests/test_steady.py",
        ]:
            if (ROOT / name).exists():
                z.write(ROOT / name, name)
    (OUT / "archive.tmp").replace(OUT / "results.zip")


def mem_free():
    if os.name == "nt":
        import ctypes

        state = (ctypes.c_ulonglong * 8)()
        state[0] = 64
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return state[2] / 2**30
    return 32


def campaign(rows, p):
    deadline = p["deadline"]
    import psutil

    nworkers = min(4, max(1, (os.cpu_count() or 4) // 2))
    # Grid work uses <=4 Simpson panels per rotating half period. Refine jobs
    # require larger matrices and are weighted accordingly in the memory guard.
    active = {}
    regular = deque()
    retry = deque()
    final = deque()
    priority = [GROUPS["modes"]["keys"][i - 1] for i in (5, 8, 9, 7, 3, 1, 2, 4, 6)]
    priority += sorted(
        (k for k in CASES if k not in priority),
        key=lambda k: (CASES[k]["dim"] * (0.70 if k in GROUPS["modes"]["keys"] else 1)),
    )
    for k in priority:
        row = rows[k]
        if row["state"] == "done":
            continue
        missing = [h for h in ORDER if h not in row["points"]]
        if not missing:
            final.append(("summary", k, [], 0))
            continue
        chunk = 5 if row["dim"] < 300 else (2 if row["dim"] < 600 else 1)
        for i in range(0, len(missing), chunk):
            regular.append(("grid", k, missing[i : i + chunk], 0))

    def weight(spec):
        return 0.19 + (CASES[spec[1]]["dim"] / 1000) ** 2 * (3.1 if spec[0] == "summary" else 1.02)

    def safe(spec):
        mem = psutil.virtual_memory()
        headroom = (mem.available - 0.30 * mem.total) / 2**30
        return weight(spec) + sum(weight(v[0]) for v in active.values()) < headroom

    pool = mp.get_context("spawn").Pool(nworkers)
    stopped = threading.Event()

    def guard():
        # Avoid letting a single long eigenproblem extend the hard wall clock.
        if not stopped.wait(max(0, deadline - time.time())):
            pool.terminate()

    watchdog = threading.Thread(target=guard, daemon=True)
    watchdog.start()
    last = 0
    updated = 0
    try:
        while regular or retry or final or active:
            if time.time() >= deadline:
                break
            for ident, (spec, task, born) in list(active.items()):
                if not task.ready():
                    continue
                del active[ident]
                kind, tag, items, attempt = spec
                row = rows[tag]
                try:
                    _, _, data, error = task.get()
                except Exception:
                    data = None
                    error = traceback.format_exc()
                if error:
                    with (OUT / "issues.log").open("a", encoding="utf8") as log:
                        log.write(json.dumps([time.time(), spec, error], ensure_ascii=False) + "\n")
                    if not attempt:
                        retry.append((kind, tag, items, 1))
                    else:
                        row["state"] = "failed"
                elif kind == "grid":
                    for r in data:
                        row["points"][r["hz"]] = r
                    if len(row["points"]) == len(GRID):
                        final.append(("summary", tag, [], 0))
                else:
                    count = sum(1 for f in case_dir(tag).glob("[0-9]*_*.json"))
                    row.update(state="done", result=data, extra=count - len(GRID))
                    print(
                        datetime.now().isoformat(),
                        tag,
                        [data[t]["hz"] for t in ("p", "v", "dip")],
                        flush=True,
                    )
                    last = 0
            while len(active) < nworkers and time.time() < deadline and mem_free() > 6.0:
                q = next((q for q in [retry, final, regular] if q and safe(q[0])), None)
                if q is None:
                    break
                spec = q.popleft()
                kind, k, items, attempt = spec
                if rows[k]["state"] != "failed":
                    rows[k]["state"] = "refine" if kind == "summary" else "grid"
                task = pool.apply_async(job, (kind, k, items, deadline))
                active[id(task)] = (spec, task, time.time())
            if time.time() - last >= 12:
                for k, row in rows.items():
                    if row["state"] == "refine":
                        row["extra"] = sum(1 for f in case_dir(k).glob("[0-9]*_*.json")) - len(GRID)
                publish(rows, p, "running", nworkers, len(active))
                last = time.time()
            time.sleep(0.15 if len(active) else 1.0)
    finally:
        stopped.set()
        pool.terminate()
        pool.join()
    rows = restore()
    for row in rows.values():
        if row["state"] != "done":
            row["state"] = "expired" if time.time() >= deadline else "failed"
    phase = (
        "complete"
        if all(v["state"] == "done" for v in rows.values())
        else ("budget" if time.time() >= deadline else "partial")
    )
    publish(rows, p, phase, nworkers, 0)
    export(rows)
    print("Ended", phase, flush=True)


def main():
    with exclusive():
        p = make_plan()
        rows = restore()
        if all(v["state"] == "done" for v in rows.values()) or time.time() >= p["deadline"]:
            phase = "complete" if all(v["state"] == "done" for v in rows.values()) else "budget"
            publish(rows, p, phase, 0, 0)
            export(rows)
            return
        publish(rows, p, "starting", 0, 0)
        try:
            campaign(rows, p)
        except Exception as exc:
            publish(rows, p, "interrupted", 0, 0, type(exc).__name__)
            raise


if __name__ == "__main__":
    mp.freeze_support()
    main()
