"""Finite-window frequency response. All plotted ordinates are propagated samples."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import math
import os

import numpy as np
from threadpoolctl import threadpool_limits
import propagate

_model = None
_stop = None


def initialize(model, stop):
    global _model, _stop
    _model, _stop = model, stop
    threadpool_limits(limits=1)


def evaluate(hz):
    return measure(_model, _stop, hz)


def measure(model, stop, hz, phases=8, tight=False):
    run = propagate.run(
        hz / 1e9,
        model,
        stop_ns=stop,
        phase_count=phases,
        front_ns=0,
        trajectory=False,
        max_step_ns=0.0015 if tight else 0.003,
        rtol=1e-12 if tight else 1e-11,
        verbose=False,
    )
    mean = run["target_Pexc_on_mean"]
    drift = abs(run["mean_observables"]["norm"] - 1)
    if (
        not math.isfinite(mean)
        or not drift < 1e-6
        or not run["monodromy_unitarity_max_entry"] < 1e-8
    ):
        raise ArithmeticError(f"{hz} Hz 的传播精度检查未通过。")
    first, leak = (run["mean_observables"][k] for k in ("target_P1", "target_leak"))
    if abs(first + leak - mean) > 1e-10:
        raise ArithmeticError("目标布居分解校验失败")
    return {
        "hz": hz,
        "mean": mean,
        "mean_p1": first,
        "mean_leak": leak,
        "samples": run["geometric_sample_count"],
        "norm_drift": drift,
    }


def refine(lo, hi, step, stop, sample):
    """Bracket local maxima. Re-evaluate the vertex and the one-sided sample-count edges."""
    coarse = list(range(lo, hi + 1, step))
    observed = {}

    def add(frequencies):
        want = sorted(set(int(f) for f in frequencies if lo <= f <= hi) - observed.keys())
        for point in sample(want):
            observed[point["hz"]] = point
        if any(f not in observed for f in want):
            raise RuntimeError("扫频数据缺失")

    def val(f):
        return observed[f]["mean"]

    def best():
        return max(sorted(observed), key=val)

    add(coarse)
    result = {"coarse_step_hz": step, "coarse_peak_hz": best(), "peak_hz": None}
    if max(map(val, coarse)) - min(map(val, coarse)) < 1e-8:
        result["status"] = "flat"
    elif best() in (lo, hi):
        result["status"] = "boundary"
    else:
        maxima = [x for x in coarse[1:-1] if val(x - step) <= val(x) >= val(x + step)]
        centers = sorted(maxima, key=val, reverse=True)[:3]
        result["coarse_local_peaks_hz"] = centers
        # Recompute, rather than interpolate, up to three competing lobes.
        spacing = step
        for factor in (5, 5):
            finer = max(1, spacing // factor)
            grids = [
                list(range(max(lo, x - spacing), min(hi, x + spacing) + 1, finer)) for x in centers
            ]
            add(f for grid in grids for f in grid)
            centers = [max(grid, key=val) for grid in grids]
            spacing = finer
        candidates = []
        for x in centers:
            if x - spacing < lo or x + spacing > hi:
                continue
            add([x - spacing, x + spacing])
            left, mid, right = val(x - spacing), val(x), val(x + spacing)
            curvature = left - 2 * mid + right
            if curvature < 0 and mid >= max(left, right):
                vertex = round(x + 0.5 * spacing * (left - right) / curvature)
                candidates.append(vertex)
            # The half-open average changes length when 8 f T is an integer.
            period = Fraction(10**9, 8) / Fraction(str(stop))
            for k in range(
                math.ceil((x - 2 * spacing) / period), math.floor((x + 2 * spacing) / period) + 1
            ):
                edge = int(k * period)
                candidates.extend([edge, edge + 1])
        add(candidates)
        peak = best()
        add([peak - spacing // 2, peak + spacing // 2])
        peak = best()
        result["fine_step_hz"] = spacing
        result["fit_trials_hz"] = sorted(set(candidates))
        if not lo < peak < hi:
            result["status"] = "boundary"
        else:
            result.update(
                status="localized",
                peak_hz=peak,
                bracket_hz=[max(lo, peak - spacing), min(hi, peak + spacing)],
                alternatives_hz=sorted(set(centers), key=val, reverse=True),
            )
    result.update(
        max_sample_hz=best(), max_mean=val(best()), points=[observed[f] for f in sorted(observed)]
    )
    return result


def scan(model, settings, progress):
    lo, hi, step = [
        round(settings[k] * scale) for k, scale in (("start", 1e9), ("end", 1e9), ("step", 1e3))
    ]
    stop = settings["duration"] * 1000
    count = (hi - lo) // step + 1
    completed = 0
    workers = min(
        4 if model["dimension"] < 410 else (2 if model["dimension"] < 600 else 1),
        os.cpu_count() or 1,
    )
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize, initargs=(model, stop)
    ) as pool:

        def sample(freqs):
            nonlocal completed
            for item in pool.map(evaluate, freqs):
                completed += 1
                if completed <= count:
                    progress(f"扫频 {completed} / {count}", 0.78 * completed / count)
                else:
                    progress(f"正在复算局部峰，已加密 {completed-count} 点", 0.83)
                yield item

        report = refine(lo, hi, step, stop, sample)
    peak = report["peak_hz"]
    if peak is not None:
        progress("加严积分容差并复核峰位", 0.9)
        half = max(1, report["fine_step_hz"] // 2)
        check = [
            measure(model, stop, f, tight=True)
            for f in [peak - half, peak, peak + half]
            if lo <= f <= hi
        ]
        center = next(p for p in check if p["hz"] == peak)
        report["tight_check"] = check
        report["tight_delta"] = abs(center["mean"] - report["max_mean"])
        report["sixteen_phase_mean"] = measure(model, stop, peak, phases=16, tight=True)["mean"]
        report["phase_delta"] = abs(report["sixteen_phase_mean"] - center["mean"])
        # A half-open time window may contain a partial last cycle.
        # A phase test that changes the mean by more than 1e-6 cannot certify this peak.
        if (report["phase_delta"] > 1e-6 or report["tight_delta"] > 1e-6
                or max(p["mean"] for p in check) > center["mean"] + 1e-7):
            report["status"] = "unstable"
            report["peak_hz"] = None
    return report
