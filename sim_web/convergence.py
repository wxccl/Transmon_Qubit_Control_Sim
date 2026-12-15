"""Fixed-device, full-basis periodic steady-state convergence experiment."""
import os

for var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"

from collections import OrderedDict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import hashlib, json, math, time, traceback
from scipy.optimize import minimize_scalar
from check_steady import CFG, model, solve, Loss
from basis import dimension
import point_store as store

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "steady_verified_v2"
LO, HI, STEP = 4695000000, 4705000000, 50000
GRID = list(range(LO, HI + 1, STEP))
ORDER = GRID[::5] + [h for h in GRID if (h - LO) % (5 * STEP)]
CONFIG = dict(CFG)
# Only modes not already defined in the original calibrated Duffing device.
for m in range(7, 24):
    CONFIG.setdefault(f"f{m}_ghz", round(0.3002 * m + 0.0828, 6))
    CONFIG.setdefault(f"gs{m}_mhz", round(1.09 * m - 1.74, 5))
    CONFIG.setdefault(f"gt{m}_mhz", round(1.16 * m - 3.51, 5))
MODE_ORDER = [15, 14, 16, 13, 12, 17, 18, 11, 19, 10, 20, 9, 21, 8, 22, 7, 23]
# The auxiliary K sweep and mode sweep explicitly test dependence on the background.
GROUPS = OrderedDict()
CASES = {}


def add(code, title, label, vec, indices, axis):
    keys = []
    for i in indices:
        v = list(vec)
        v[axis] = i
        m, d, l, k, b = v
        tag = f"M{m}_d{d}_L{l}_K{k}_B{b}"
        CASES[tag] = dict(
            tag=tag, m=m, d=d, l=l, k=k, b=b, ids=sorted(MODE_ORDER[:m]), dim=dimension(m, d, l, k, b)
        )
        keys.append(tag)
    GROUPS[code] = dict(title=title, label=label, axis="mdlkb"[axis], keys=keys)


add("modes", "传输线模式", "模式数", [5, 4, 4, 4, 2], range(1, 18), 0)
add("levels", "两端能级", "每端级数", [5, 4, 4, 14, 2], range(2, 9), 1)
add("photons", "全场光子", "光子上限", [5, 4, 7, 6, 2], range(1, 7), 4)
add("states", "单模式容量", "每模态数", [5, 4, 4, 6, 6], range(2, 8), 2)
add("joint", "联合激发", "联合上限", [5, 6, 4, 4, 2], range(2, 13), 3)
add("control", "四级联合对照", "联合上限", [5, 4, 4, 4, 2], range(2, 9), 3)
add("wide", "解除联合限制", "模式数", [5, 4, 4, 8, 2], range(3, 10), 0)
LIMITS = dict(fp=10000, fv=10000, fdip=10000, p=0.001, v=0.01, dip=0.01)
METRICS = [("p", "mean", 1), ("v", "amplitude_uv", 1), ("dip", "amplitude_uv", -1)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint():
    names = [
        "basis.py",
        "point_store.py",
        "joint_scan.py",
        "model.py",
        "steady.py",
        "device.json",
        "calibration.json",
        "settings.py",
        "check_steady.py",
        "convergence.py",
        "run_convergence.py",
    ]
    return {name: sha((ROOT / "sim_web" / name).read_bytes()) for name in names}


def plan():
    return dict(
        hardware_parameters=CONFIG,
        loss=asdict(Loss()),
        grid_hz=GRID,
        mode_order=MODE_ORDER,
        thresholds=LIMITS,
        groups=GROUPS,
        cases=CASES,
        sha256=fingerprint(),
        rule="Four consecutive increments; five different nested bases. Full range of each metric within limit. V and dip relative to smallest. Every larger level must pass too. Separate frequency, height and voltage verdicts.",
        phase_intervals=[4, 8, 16],
        budget_s=86400,
    )


def dump(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    atomic(path, text)


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf8")
    for i in range(12):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.06)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def case_dir(tag):
    return OUT / "points" / tag


def system(tag):
    c = CASES[tag]
    store.validate(c, CONFIG)
    return _system(json.dumps(c, sort_keys=True), json.dumps(CONFIG, sort_keys=True))


@lru_cache(1)
def _system(spec, config):
    c = json.loads(spec)
    m = model.build(
        json.loads(config),
        c["ids"],
        levels=c["d"],
        bus_levels=c["l"],
        total_cutoff=c["k"],
        field_cap=c["b"],
        max_dimension=1700,
    )
    if len(m["states"]) != c["dim"]:
        raise ValueError(tag)
    return m


def check(r, h, n, c):
    if (
        r["hz"] != h
        or r["n"] != n
        or r["dim"] != c["dim"]
        or not all(math.isfinite(v) for v in r.values())
        or max(r["residual"], r["inner"]) >= 1e-9
        or r["trace_error"] >= 1e-8
        or r["min_eig"] < -1e-8
        or not -1e-10 <= r["mean"] <= 1 + 1e-10
        or abs(r["mean"] - r["mean_p1"] - r["leak"]) >= 1e-9
        or max(r["modulus"], r["coherent_residual"]) >= 1e-8
    ):
        raise ArithmeticError(f"Rejected periodic state {c['tag']} {h} n={n}")


def checked_point(path, c, h, n, cfg=None, gpu=False):
    key = store.identity(c, CONFIG if cfg is None else cfg, Loss(), h, n, gpu)
    r = store.unwrap(read(path), key)
    check(r, h, n, c)
    return r


def point(tag, h, n, deadline):
    h = int(h)
    if time.time() >= deadline:
        raise TimeoutError("budget")
    path = case_dir(tag) / f"{h}_{n}.json"
    if path.exists():
        return checked_point(path, CASES[tag], h, n)
    store.memory_guard(CASES[tag], n)
    start = time.monotonic()
    try:
        r = solve(system(tag), h * 1.0e-9, n=n, diagnose=True)
        check(r, h, n, CASES[tag])
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        dump(path.with_suffix(".retry"), dict(reason=str(exc)))
        r = solve(system(tag), h * 1.0e-9, n=n, diagnose=True, rtol=7e-13, maxiter=480)
        check(r, h, n, CASES[tag])
    r["seconds"] = time.monotonic() - start
    dump(path, store.wrap(r, store.identity(CASES[tag], CONFIG, Loss(), h, n)))
    return r


def extrema(grid, field, sign):
    def score(r):
        return sign * r[field]

    return [
        i
        for i in range(1, len(grid) - 1)
        if score(grid[i]) >= max(score(grid[i - 1]), score(grid[i + 1]))
        and score(grid[i]) > min(score(grid[i - 1]), score(grid[i + 1]))
    ]


def refine(grid, field, sign, ev):
    """Locate all grid-resolved local extrema, including possible edge maxima.
    Estimate phase sensitivity by repeating the leading extremum with twice the
    phase resolution and checking both sides. No interpolated ordinates.
    """

    def score(r):
        return sign * r[field]

    def polish(h, left, right, n):
        visits = [ev(h, n)]

        def target(x):
            r = ev(h + round(x), n)
            visits.append(r)
            return -score(r)

        # At a deep voltage minimum, even a few Hz can dominate the relative
        # voltage tolerance. Resolve the discrete-Hz minimum on the fine phase
        # grids without relaxing the test or replacing the original grid data.
        deep_min = field == "amplitude_uv" and sign < 0 and n >= 8
        result = minimize_scalar(
            target, bounds=(left - h, right - h), method="bounded",
            options={"xatol": 0.25 if deep_min else 35, "maxiter": 55},
        )
        if not result.success:
            raise ArithmeticError("frequency refinement")
        if deep_min:
            winner = max(visits, key=score)["hz"]
            for neighbor in (winner - 1, winner + 1):
                if left <= neighbor <= right:
                    visits.append(ev(neighbor, n))
        return max(visits, key=score)

    candidates = [grid[0], grid[-1]]
    for i in extrema(grid, field, sign):
        candidates.append(polish(grid[i]["hz"], grid[i - 1]["hz"], grid[i + 1]["hz"], 4))
    best = max(candidates, key=score)
    # Cross-check all close contenders so that a switch in the dominant peak is visible.
    margin = 1e-5
    rivals = sorted([r for r in candidates if score(best) - score(r) <= margin], key=score, reverse=True)
    verified = []
    for r in rivals:
        h = r["hz"]
        lo = max(LO, h - 5000)
        hi = min(HI, h + 5000)
        if h in (LO, HI):
            q = ev(h, 8)
        else:
            q = polish(h, lo, hi, 8)
        c = q["hz"]
        l = ev(max(LO, c - 1000), 8)
        u = ev(min(HI, c + 1000), 8)
        # Re-localize on the 16-phase mesh. A height-only test can miss a peak shift.
        q16 = polish(c, max(LO, c - 5000), min(HI, c + 5000), 16) if LO < c < HI else ev(c, 16)
        fine = ev(c, 16)
        delta = abs(q[field] - fine[field])
        ok = (
            LO < c < HI
            and abs(c - h) <= 1000
            and abs(c - q16["hz"]) <= 1000
            and score(q) >= max(score(l), score(u))
            and delta <= (1e-6 if field == "mean" else max(1e-10, abs(fine[field]) * 1e-4))
        )
        verified.append(
            dict(
                hz=c,
                value=fine[field],
                stability_hz=max(abs(c - h), abs(c - q16["hz"])),
                phase16_hz=q16["hz"],
                mesh_delta=delta,
                interior=LO < c < HI,
                ok=ok,
                coarse_hz=h,
                mean=fine["mean"],
                v=fine["amplitude_uv"],
                p1=fine["mean_p1"],
                leak=fine["leak"],
                photons=fine["mean_photons"],
                min_eig=fine["min_eig"],
            )
        )
    winner = max(verified, key=lambda x: sign * x["value"])
    winner["ambiguous"] = any(
        abs(t["hz"] - winner["hz"]) > 10000
        and abs(t["value"] - winner["value"]) <= 2 * (winner["mesh_delta"] + t["mesh_delta"] + 1e-10)
        for t in verified
    )
    winner["ok"] = winner["ok"] and not winner["ambiguous"]
    winner["tested_candidates"] = [(r["hz"], r[field]) for r in candidates]
    return winner


def summarize(tag, deadline):
    ev = lambda h, n: point(tag, h, n, deadline)
    grid = [ev(h, 4) for h in GRID]
    static = model.prepare(system(tag), "ground")
    result = dict(static=static)
    for name, field, sign in METRICS:
        result[name] = refine(grid, field, sign, ev)
    dump(
        case_dir(tag) / "summary.json",
        store.wrap(result, store.identity(CASES[tag], CONFIG, Loss(), GRID[0], 4)),
    )
    return result


def job(kind, tag, points, deadline):
    try:
        if kind == "grid":
            data = [point(tag, h, 4, deadline) for h in points]
        else:
            data = summarize(tag, deadline)
        return kind, tag, data, None
    except Exception:
        return kind, tag, None, traceback.format_exc(limit=6)


def judge(series, axis):
    """Only the terminal run of consecutive effective enlargements counts."""
    fields = {"fp": "p", "fv": "v", "fdip": "dip", "p": "p", "v": "v", "dip": "dip"}

    def eligible(row, obj):
        return row.get("result", {}).get(obj, {}).get("ok", False) and row.get("state") == "done"

    out = {}
    for name, obj in fields.items():
        limit = LIMITS[name]
        vals = []
        steps = 0
        for i in range(len(series) - 1, -1, -1):
            r = series[i]
            if not eligible(r, obj):
                break
            if vals and (
                series[i + 1][axis] != r[axis] + 1
                or series[i + 1]["dim"] <= r["dim"]
                or not set(r["ids"]).issubset(series[i + 1]["ids"])
            ):
                break
            v = r["result"][obj]["hz" if name.startswith("f") else "value"]
            if not math.isfinite(v):
                break
            vals.append(v)
            span = max(vals) - min(vals)
            if name in ("v", "dip"):
                if min(vals) <= 0:
                    break
                span /= min(vals)
            if span > limit:
                break
            steps = len(vals) - 1
        out[name] = steps
    return out
