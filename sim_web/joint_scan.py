"""Joint truncation validation. Each record is bound to a specific finite basis."""
from convergence import (
    CONFIG,
    MODE_ORDER,
    ROOT,
    GRID,
    ORDER,
    METRICS,
    LIMITS,
    check,
    model,
    dimension,
    solve,
    read,
    dump,
    sha,
    refine,
    Loss,
)
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
import os, time, json, sys, traceback, multiprocessing, itertools, contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import point_store as store
from point_store import expect

D = ROOT / "runs/joint_verified_v4"
# Extend only the joint protocol. The original 17-mode scan retains its old order.
MODE_ORDER = [*MODE_ORDER, 6, 24, 5, 25]
CONFIG = CONFIG.copy()
for i in MODE_ORDER:
    CONFIG.setdefault(f"f{i}_ghz", round(0.3002 * i + 0.0828, 6))
    CONFIG.setdefault(f"gs{i}_mhz", round(1.09 * i - 1.74, 5))
    CONFIG.setdefault(f"gt{i}_mhz", round(1.16 * i - 3.51, 5))
F = Path(__file__).resolve().parent


def case(m, d, l, k, b):
    expect(type(m) is int and 1 <= m <= len(MODE_ORDER), "unsupported mode count")
    return dict(
        m=m,
        d=d,
        l=l,
        k=k,
        b=b,
        ids=sorted(MODE_ORDER[:m]),
        dim=dimension(m, d, l, k, b),
        tag=f"m{m}d{d}l{l}k{k}b{b}",
    )


def axes(m, d, l, k, b):
    expect(l - 1 <= b <= k and d - 1 <= k, "invalid joint truncation range")
    ret = {key: [] for key in ("d", "l", "b", "k", "together")}
    for j in range(4, -1, -1):
        for key in ret:
            a = [d, l, k, b]
            for i, z in enumerate("dlkb"):
                if key in (z, "together"):
                    a[i] -= j
            expect(a[0] >= 2 and a[1] >= 2 and a[2] > 0 and a[3] > 0, "need five distinct truncations")
            q = case(m, *a)
            if m == 1:
                # One physical oscillator. Only min(l-1,k,b) matters.
                n = min(a[1] - 1, a[2], a[3])
                q = case(m, a[0], n + 1, a[2], n)
            ret[key].append(q)
    return ret


def pack(spec):
    seq = axes(*spec)
    tasks = {c["tag"]: c for series in seq.values() for c in series}
    return dict(spec=spec, series={k: [v["tag"] for v in vs] for k, vs in seq.items()}, tasks=tasks)


def study(m, d, l, k, b):
    return D / "studies" / case(m, d, l, k, b)["tag"]


def root(c):
    tag = c["tag"]
    expect(tag and tag.isascii() and tag.replace("_", "").isalnum(), "invalid case tag")
    return D / "scans" / tag


@lru_cache(2)
def _system(ids, d, l, k, b, config):
    return model.build(
        json.loads(config), ids, levels=d, bus_levels=l, total_cutoff=k, field_cap=b, max_dimension=8000
    )


def get_model(c, cfg=None):
    cfg = CONFIG if cfg is None else cfg
    store.validate(c, cfg)
    result = _system(
        tuple(c["ids"]), *(c[x] for x in "dlkb"), json.dumps(cfg, sort_keys=True, allow_nan=False)
    )
    expect(
        result["metadata"]["mode_indices"] == list(c["ids"]) and result["dimension"] == c["dim"],
        "wrong Hamiltonian for the requested basis",
    )
    return result


def system(m, d, l, k, b):
    return get_model(case(m, d, l, k, b))


def physics():
    names = [
        "point_store.py",
        "check_steady.py",
        "basis.py",
        "model.py",
        "convergence.py",
        "steady.py",
        "steady_cuda.py",
        "joint_scan.py",
    ]
    return dict(
        cfg=CONFIG,
        loss=asdict(Loss()),
        limits=LIMITS,
        grid=GRID,
        hashes={f: sha((F / f).read_bytes()) for f in names},
    )


def assert_frozen(path, obj):
    if path.exists():
        expect(read(path) == obj, path)
    else:
        dump(path, obj)


def bind(c):
    store.validate(c, CONFIG)
    assert_frozen(D / "protocol.json", physics())
    assert_frozen(root(c) / "basis.json", c)


def point(c, h, n, dev):
    expect(dev in ("cpu", "gpu"), "unknown solver")
    key = store.identity(c, CONFIG, Loss(), h, n, dev == "gpu")
    f = root(c) / f"{h}_{n}.json"
    if f.is_file():
        return load_point(c, h, n)
    store.memory_guard(c, n)
    m = get_model(c)
    start = time.time()
    for tol in (2e-12, 7e-13, 1.9e-13, 5e-14, 1.5e-14):
        try:
            if dev == "gpu":
                from steady_cuda import gpu_solve

                r = gpu_solve(m, h, n, rtol=tol, maxiter=600)
            else:
                r = solve(m, h * 1e-9, n=n, rtol=tol, maxiter=600, diagnose=True)
            check(r, h, n, c)
            break
        except (ArithmeticError, ValueError, RuntimeError) as err:
            dump(f.with_suffix(".retry" + str(tol)), dict(why=str(err), rtol=tol))
    else:
        raise ArithmeticError((c["tag"], h, n))
    r.update(seconds=time.time() - start, gpu=int(dev == "gpu"), rtol=tol)
    if f.exists():
        raise FileExistsError(str(f))
    dump(f, store.wrap(r, key))
    return r


def load_point(c, h, n):
    path = root(c) / f"{h}_{n}.json"
    raw = read(path)
    gpu = raw.get("value", {}).get("gpu")
    expect(gpu in (0, 1), "legacy or unbound point")
    r = store.unwrap(raw, store.identity(c, CONFIG, Loss(), h, n, bool(gpu)))
    check(r, h, n, c)
    return r


def summary_key(c):
    return store.digest([c, physics(), METRICS])


def grid_point(args):
    c, h = args
    point(c, h, 4, "cpu")
    return c["tag"]


def finish(c, dev="cpu"):
    folder = root(c)

    def ev(h, n):
        return point(c, h, n, dev)

    vals = [ev(h, 4) for h in GRID]
    result = {key: refine(vals, field, s, ev) for key, field, s in METRICS}
    result["static"] = model.prepare(get_model(c), "ground")
    result["count"] = sum(1 for _ in folder.glob("[0-9]*_*.json"))
    dump(folder / "result.json", store.wrap(result, summary_key(c)))
    return c["tag"], [result[k]["hz"] for k in ("p", "v", "dip")]


def read_result(c):
    return store.unwrap(read(root(c) / "result.json"), summary_key(c))


def stats(vals):
    spans = {}
    ok = {}
    for key, lim in LIMITS.items():
        k = key.lstrip("f")
        arr = [z[k]["hz" if key.startswith("f") else "value"] for z in vals]
        x = max(arr) - min(arr)
        if key in ("v", "dip"):
            x /= min(arr)
        spans[key] = x
        ok[key] = all(z[k]["ok"] for z in vals) and x <= lim
    return dict(span=spans, good=ok, passed=all(ok.values()))


def gate(spec):
    folder = study(*spec)
    p = pack(spec)
    assert_frozen(folder / "plan.json", p)
    by = {k: read_result(c) for k, c in p["tasks"].items() if (root(c) / "result.json").exists()}
    out = dict(rows=len(by), required=len(p["tasks"]), spec=spec, passed=False, axes={})
    for key, ts in p["series"].items():
        dims = [p["tasks"][k]["dim"] for k in ts]
        if all(t in by for t in ts):
            z = stats([by[t] for t in ts])
            z["growing"] = all(x < y for x, y in zip(dims, dims[1:]))
            z["passed"] &= z["growing"]
            out["axes"][key] = z
    if len(by) == len(p["tasks"]):
        out["pooled"] = stats(list(by.values()))
        out["passed"] = all(z["passed"] for z in out["axes"].values()) and out["pooled"]["passed"]
    dump(folder / "gate.json", out)
    return out


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as h:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cpu(spec, nworker):
    expect(1 <= nworker <= 4, "choose 1 to 4 workers")
    store.memory_guard(case(*spec), 16, workers=nworker)
    folder = study(*spec)
    with lock(folder / "cpu.lock"):
        g = gate(spec)
        todo = [c for c in pack(spec)["tasks"].values() if not (root(c) / "result.json").exists()]
        for c in todo:
            bind(c)
        todo.sort(key=lambda q: -q["dim"])
        now = time.time()
        completed = 0
        print("start", time.time(), g["rows"], len(todo), flush=True)
        with ProcessPoolExecutor(
            max_workers=nworker, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            tasks = [pool.submit(grid_point, (c, h)) for c in todo for h in ORDER]
            last = 0
            for f in as_completed(tasks):
                f.result()
                completed += 1
                if time.time() - last > 10:
                    last = time.time()
                    dump(
                        folder / "status.json",
                        dict(stage="grid", completed=completed, total=len(tasks), updated=last),
                    )
            parts = [pool.submit(finish, c) for c in todo]
            for f in as_completed(parts):
                print(time.time(), *f.result(), flush=True)
                gate(spec)
        g = gate(spec)
        dump(
            folder / "status.json",
            dict(stage="finished", wall=time.time() - now, passed=g["passed"], updated=time.time()),
        )
        print(json.dumps(g), flush=True)


if __name__ == "__main__":
    spec = list(map(int, sys.argv[2:7]))
    if sys.argv[1] == "cpu":
        cpu(spec, int(sys.argv[7]))
    elif sys.argv[1] == "plan":
        print(json.dumps(pack(spec)))
    elif sys.argv[1] == "check":
        print(json.dumps(gate(spec)))
