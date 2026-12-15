"""Reproduce the periodic-state scans. Run from the repository root."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from dataclasses import asdict
import json, csv, sys, time
import numpy as np
from scipy.optimize import minimize_scalar
from settings import MODES, validate
import model
from reproduce import scenario
from steady import Loss, solve
import point_store as store
from basis import dimension

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "stationary_verified_v2"
CFG = validate(scenario("calibrated", ["5"], "excited"))
BASE = (5, 4, 4, 4, 2)
CASES = dict(
    base=BASE,
    M1=(1, 4, 4, 4, 2),
    M3=(3, 4, 4, 4, 2),
    M4=(4, 4, 4, 4, 2),
    M6=(6, 4, 4, 4, 2),
    M7=(7, 4, 4, 4, 2),
    D2=(5, 2, 4, 4, 2),
    D3=(5, 3, 4, 4, 2),
    D5=(5, 5, 4, 4, 2),
    L2=(5, 4, 2, 4, 2),
    L3=(5, 4, 3, 4, 2),
    B1=(5, 4, 4, 4, 1),
    B3=(5, 4, 4, 4, 3),
    B4=(5, 4, 4, 4, 4),
    B4L5=(5, 4, 5, 4, 4),
    K2=(5, 4, 4, 2, 2),
    K3=(5, 4, 4, 3, 2),
    K5=(5, 4, 4, 5, 2),
    K6=(5, 4, 4, 6, 2),
    K7=(5, 4, 4, 7, 2),
    K8=(5, 4, 4, 8, 2),
    raised=(5, 5, 4, 5, 3),
    sameT=BASE,
    halfLoss=BASE,
    doubleLoss=BASE,
    echo=BASE,
)
LOSSES = dict(
    sameT=Loss(equal_q=False),
    halfLoss=Loss(other_rate_scale=0.5),
    doubleLoss=Loss(other_rate_scale=2.0),
    echo=Loss(source_t2=9.08, target_t2=8.77),
)
IDS = {**{int(k): v for k, v in MODES.items()}, 1: [15], 4: list(range(13, 17)), 6: list(range(12, 18))}


def get(key):
    return _model(CASES[key], tuple(IDS[CASES[key][0]]), json.dumps(CFG, sort_keys=True))


@lru_cache(maxsize=3)
def _model(shape, ids, cfg):
    m, d, L, K, B = shape
    return model.build(json.loads(cfg), ids, levels=d, bus_levels=L, total_cutoff=K, field_cap=B)


def evaluate(task):
    key, hz, n = task
    fn = OUT / key / f"{hz}_{n}.json"
    m, d, l, k, b = CASES[key]
    case = dict(m=m, d=d, l=l, k=k, b=b, dim=dimension(m, d, l, k, b), ids=IDS[m])
    loss = LOSSES.get(key, Loss())
    sig = store.identity(case, CFG, loss, hz, n)
    if fn.exists():
        return store.unwrap(json.loads(fn.read_text()), sig)
    store.memory_guard(case, n)
    r = solve(get(key), hz / 1e9, loss=loss, n=n, diagnose=True)
    if (
        r["min_eig"] < -1e-8
        or r["trace_error"] > 1e-8
        or r["modulus"] > 1e-8
        or r["coherent_residual"] > 1e-8
    ):
        raise ArithmeticError(r)
    fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store.wrap(r, sig), allow_nan=False))
    tmp.replace(fn)
    return r


def peaks(key, grid):
    rows = [evaluate((key, hz, 4)) for hz in grid]
    best = {}
    for feat, f, sign in [("p", "mean", 1), ("v", "amplitude_uv", 1), ("dip", "amplitude_uv", -1)]:
        obj = lambda x: -sign * x[f]
        candidates = (
            rows if feat != "dip" else [r for r in rows if abs(r["hz"] - best["p"]["hz"]) <= 1500000]
        )
        top = min(candidates, key=obj)
        i = rows.index(top)
        if 0 < i < len(rows) - 1 and obj(top) <= min(obj(rows[i - 1]), obj(rows[i + 1])):
            points = []

            def cost(x):
                val = evaluate((key, int(round(x)), 4))
                points.append(val)
                return obj(val)

            minimize_scalar(
                cost, method="bounded", bounds=(grid[i - 1], grid[i + 1]), options=dict(xatol=200)
            )
            top = min([top] + points, key=obj)
        best[feat] = top
    m = get(key)
    s = model.prepare(m, "ground")
    result = dict(
        case=key,
        settings=CASES[key],
        ids=m["metadata"]["mode_indices"],
        loss=asdict(LOSSES.get(key, Loss())),
        static=s,
        grid=grid,
        **best,
    )
    path = OUT / key / "scan.json"
    path.write_text(json.dumps(result, indent=2))
    return (
        key,
        best["p"]["hz"],
        best["p"]["mean"],
        best["v"]["hz"],
        best["v"]["amplitude_uv"],
        best["dip"]["hz"],
    )


def refine(task):
    return peaks(*task)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only", nargs="+", choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    start = time.time()
    grid = list(range(4695000000, 4705000001, 250000))
    jobs = [(name, grid) for name in args.only]
    store.memory_guard({"dim": max(dimension(*CASES[k]) for k in args.only)}, 4, workers=args.workers)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, g in jobs:
            fs = list(pool.map(evaluate, [(key, hz, 4) for hz in g]))
            print(key, "grid", len(fs), round(time.time() - start), flush=True)
        for r in pool.map(refine, jobs):
            print("peak", r, round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
