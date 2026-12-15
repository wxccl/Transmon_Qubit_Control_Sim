"""Single-worker, resumable three-mode prerequisite and fixed-cutoff mode ladder."""
import os
import sys
import time
import subprocess
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import psutil
import joint_scan as js
import joint_accept as audit

OUT = js.ROOT / "runs" / "three_first_v1"
WINDOWS = [(8, 7, 9, 6), (8, 7, 10, 6), (9, 8, 10, 7), (9, 8, 11, 7)]
STATUS = OUT / "progress.json"


def status(state, **kw):
    js.dump(STATUS, dict(state=state, updated=time.time(), ram=psutil.virtual_memory().percent, **kw))


def plan(spec):
    p = js.pack([3, *spec])
    for tags in p["series"].values():
        sizes = [p["tasks"][t]["dim"] for t in tags]
        js.expect(len(sizes) == 5 and all(a < b for a, b in zip(sizes, sizes[1:])), "inactive cutoff")
    return sorted(p["tasks"].values(), key=lambda c: c["dim"])


def compute(c, spec, stage):
    from steady_cuda import cp
    js.bind(c)
    home = js.root(c)
    with js.lock(home / "point-series.lock"):
        if not (home / "result.json").exists():
            status(stage, case=c, window=spec, grid_done=0)
            while psutil.virtual_memory().percent >= 60:
                time.sleep(5)
            js.store.memory_guard(c, 16)
            device = "cpu" if c["dim"] < 220 else "gpu"
            if device == "gpu":
                cp.get_default_memory_pool().free_all_blocks()
                free, total = cp.cuda.runtime.memGetInfo()
                if c["dim"]**2 * 2200 > min(free - 2**30, .65*total):
                    device = "cpu"
            for i, h in enumerate(js.GRID, 1):
                while psutil.virtual_memory().percent >= 60:
                    time.sleep(5)
                js.point(c, h, 4, device)
                status(stage, case=c, window=spec, grid_done=i, device=device)
            js.finish(c, device)
        audit.replay(c)
        result = js.read_result(c)
        js.expect(all(result[k]["ok"] for k, _, _ in js.METRICS), "unresolved extremum: " + c["tag"])
        print(c["tag"], result["p"]["hz"], flush=True)
        return result


def ladder(spec):
    audit.require([3, *spec])
    rows = []
    values = []
    for m in range(3, len(js.MODE_ORDER)+1):
        c = js.case(m, *spec)
        r = compute(c, spec, "fixed_cutoffs")
        values.append(r)
        h = r["p"]["hz"]
        rows.append(dict(modes=c["ids"], hz=h, shift_from_three_hz=h-rows[0]["hz"] if rows else 0,
                         step_hz=h-rows[-1]["hz"] if rows else None, mean=r["p"]["value"]))
        passed = len(rows) >= 5 and js.stats(values[-5:])["passed"]
        js.dump(OUT / "ladder.json", dict(fixed=spec, rows=rows, last_four_steps_passed=passed))
        if passed:
            status("four_mode_increments_passed_at_fixed_cutoffs", window=spec, m=m)
            return
    status("mode_order_exhausted", window=spec)


def run():
    from steady_cuda import cp
    js.expect(js.Loss().equal_q and js.Loss().other_rate_scale == 1.0, "unsupported accelerator bath")
    cp.get_default_memory_pool().set_limit(fraction=.65)
    js.D = OUT
    js.assert_frozen(OUT / "campaign.json", dict(windows=[list(x) for x in WINDOWS],
                     modes=js.MODE_ORDER, physics=js.physics(),
                     code={f:js.store.implementation(f) for f in ("three_first.py","joint_accept.py")}))
    for spec in WINDOWS:
        vals = []
        for c in plan(spec):
            vals.append(compute(c, spec, "three_modes"))
            partial = js.stats(vals)
            js.dump(OUT / ("window_" + "_".join(map(str,spec)) + ".json"),
                    dict(completed=len(vals), span=partial["span"], excludes_window=not partial["passed"]))
            # A range cannot shrink by adding points. Only reject early, never accept early.
            if not partial["passed"]:
                break
        else:
            if audit.certify([3, *spec])["gate"]["passed"]:
                ladder(spec)
                return
    status("no_window_passed")


def cap():
    # A Windows private-commit ceiling plus an external physical-memory watchdog.
    import win32job as wj
    import win32api
    global job
    job = wj.CreateJobObject(None, "ThreeFirst-" + str(os.getpid()))
    key = wj.JobObjectExtendedLimitInformation
    info = wj.QueryInformationJobObject(job, key)
    mem = psutil.virtual_memory()
    info["ProcessMemoryLimit"] = int(min(.27*mem.total, mem.available-.34*mem.total))
    js.expect(info["ProcessMemoryLimit"] > 2**30, "low memory at launch")
    info["BasicLimitInformation"]["LimitFlags"] |= wj.JOB_OBJECT_LIMIT_PROCESS_MEMORY
    wj.SetInformationJobObject(job, key, info)
    wj.AssignProcessToJobObject(job, win32api.GetCurrentProcess())


def supervise():
    with js.lock(OUT / "supervisor.lock"):
        while True:
            while psutil.virtual_memory().percent >= 55:
                time.sleep(10)
            proc = subprocess.Popen([sys.executable, "-B", "-u", __file__, "--worker"])
            try:
                while proc.poll() is None:
                    if psutil.virtual_memory().percent >= 67:
                        proc.kill()
                        proc.wait()
                        status("paused_for_ram")
                        time.sleep(30)
                        break
                    time.sleep(.25)
                else:
                    if proc.returncode:
                        status("worker_error", code=proc.returncode)
                    return proc.returncode
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        if os.name == "nt":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            cap()
        with js.lock(OUT / "worker.lock"):
            run()
    elif len(sys.argv) == 1:
        sys.exit(supervise())
    else:
        raise SystemExit("Run without arguments")
