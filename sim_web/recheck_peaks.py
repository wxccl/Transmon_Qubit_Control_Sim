"""Recheck published local extrema without opening or rewriting the frozen caches."""
from joint_scan import CONFIG, ROOT, case, check, dump, get_model, solve
from joint_probe import config as high_pair
from point_store import expect
from calibrate import calibration_report
from settings import BASE
import argparse
import psutil
from threadpoolctl import threadpool_limits


def point(c, cfg, h, n):
    # Reserve 30% of host RAM plus room for one dense solve. No parallel workers.
    mem = psutil.virtual_memory()
    if mem.available - 0.30 * mem.total < 2**28 + c["dim"] ** 2 * (560 + 120 * n):
        raise MemoryError("Insufficient memory under the 70% machine budget")
    m = get_model(c, cfg)
    for tol in (2e-12, 7e-13, 1.9e-13):
        try:
            row = solve(m, h * 1e-9, n=n, rtol=tol, maxiter=600, diagnose=True)
            check(row, h, n, c)
            return row
        except ArithmeticError:
            if tol == 1.9e-13:
                raise


def run(large=False):
    original = calibration_report(BASE)
    alternate = calibration_report(BASE, True)
    for key, val in original["parameters"].items():
        expect(abs(CONFIG[key] - val) < 1e-11, "calibration drift")
    cfg = dict(CONFIG, **alternate["parameters"])
    report = dict(baseline=original, source_fit=alternate, checks=[])
    dst = ROOT / "runs" / "verified_peaks" / ("full.json" if large else "small.json")
    tasks = [
        (case(5, 4, 4, 4, 2), 4698150700, 4698411688),
        (case(5, 4, 4, 5, 2), 4697973862, 4698137546),
        (case(5, 4, 4, 4, 3), 4698113199, 4698156953),
        (case(5, 5, 4, 4, 2), 4698150955, 4698419299),
        (case(5, 5, 4, 5, 3), 4698118682, 4698062467),
    ]
    for c, h1, h2 in tasks:
        for label, dev, h in [("original", CONFIG, h1), ("source_fit", cfg, h2)]:
            # Independently recompute BOTH neighbours on the finer grid.
            rows = [point(c, dev, h + offset, 16) for offset in (-1000, 0, 1000)]
            expect(rows[1]["mean"] > max(rows[i]["mean"] for i in (0, 2)), "unconfirmed local peak")
            report["checks"].append(dict(case=c, label=label, center_hz=h, points=rows))
            dump(dst, report)
            print(c["tag"], label, h, rows[1]["mean"], flush=True)
    if large:
        for c, h, p in [
            (case(1, 9, 10, 11, 9), 4698788506, 0.4888611021745552),
            (case(2, 9, 10, 11, 9), 4699145428, 0.48911022766832074),
            (high_pair(), 4698522046, 0.48881733458461246),
        ]:
            row = point(c, CONFIG, h, 8)
            expect(abs(row["mean"] - p) < 1.0e-7, "published mean mismatch")
            report["checks"].append(dict(case=c, label="original", center_hz=h, points=[row]))
            dump(dst, report)
            print(c["tag"], h, row["mean"], flush=True)
    report["complete"] = True
    dump(dst, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--large", action="store_true")
    opts = p.parse_args()
    if hasattr(psutil, "IDLE_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    with threadpool_limits(limits=1):
        run(opts.large)
