"""Resume the frozen three-mode experiment with damped fixed-point updates."""
import os
import subprocess
import sys
import time
import three_first as t
from three_first import js, psutil, OUT, status

BASE = (5, 6, 7, 5)
STALLED = ("m3d9l8k6b7", 4698400000, 4)


def policy():
    return dict(source=js.store.implementation("steady_relaxed.py"), scales=[.5, .25],
                maxiter=1200, rtol=2e-12, first=list(STALLED))


def verify_policy(folder):
    spec = policy()
    path = folder / "relaxation.json"
    if path.exists():
        js.expect(js.read(path) == spec, "different relaxation policy")
    for point in (folder / "scans").glob("*/[0-9]*_*.json"):
        value = js.read(point)["value"]
        if "relaxation" in value:
            js.expect(path.exists() and value["relaxation"] in spec["scales"] and
                      value["relax_code"] == int(spec["source"][:12], 16) and
                      value["maxiter"] == spec["maxiter"] and value["rtol"] == spec["rtol"],
                      "unverified numerical update")


def comparisons():
    # At L=B+1 every larger L is redundant. Check the previous effective step.
    yield js.case(3, *BASE)
    for i, delta in enumerate((1, -1, 1, 1)):
        values = list(BASE)
        values[i] += delta
        yield js.case(3, *values)


def recover(tag, h, n):
    from steady_relaxed import relaxed_solve
    folder = OUT / "scans" / tag
    c = js.read(folder / "basis.json")
    js.expect(js.root(c) == folder and c == js.case(*(c[k] for k in "mdlkb")), "bad basis")
    js.bind(c)
    with js.lock(folder / "point-series.lock"):
        dest = folder / f"{h}_{n}.json"
        if dest.exists():
            return js.load_point(c, h, n)
        reasons = [js.read(f)["why"] for f in folder.glob(f"{h}_{n}.retry*")]
        continuation = tag == STALLED[0] and n == 4 and h in js.GRID and h > STALLED[1]
        js.expect(continuation or "periodic iteration" in reasons, "not a GPU iteration failure")
        spec = policy()
        js.assert_frozen(OUT / "relaxation.json", spec)
        while psutil.virtual_memory().percent >= 60:
            time.sleep(5)
        status("iteration_retry", case=c, hz=h, phases=n, maxiter=spec["maxiter"],
               grid_done=sum((folder / f"{x}_4.json").exists() for x in js.GRID))
        js.store.memory_guard(c, n)
        started = time.time()
        tol = spec["rtol"]
        for scale in spec["scales"]:
            try:
                row = relaxed_solve(js.get_model(c), h, n, scale=scale, rtol=tol, maxiter=spec["maxiter"])
                break
            except ArithmeticError as exc:
                if str(exc) != "periodic iteration" or scale == spec["scales"][-1]:
                    raise
        js.check(row, h, n, c)
        js.expect(row["coherent_residual"] < 2e-9, "propagator error")
        row.update(seconds=time.time()-started, gpu=1, rtol=tol, maxiter=spec["maxiter"],
                   relaxation=scale, relax_code=int(spec["source"][:12], 16))
        key = js.store.identity(c, js.CONFIG, js.Loss(), h, n, True)
        js.expect(not dest.exists(), "concurrent point")
        js.dump(dest, js.store.wrap(row, key))
        print("Recovered", tag, h, n, row["n_iter"], row["residual"], row["inner"], flush=True)
        return js.load_point(c, h, n)


def worker():
    from steady_cuda import cp
    js.D = OUT
    cp.get_default_memory_pool().set_limit(fraction=.65)
    js.assert_frozen(OUT / "campaign.json", dict(windows=[list(x) for x in t.WINDOWS],
                     modes=js.MODE_ORDER, physics=js.physics(),
                     code={f:js.store.implementation(f) for f in ("three_first.py","joint_accept.py")}))
    verify_policy(OUT)
    stalled = OUT / "scans" / STALLED[0]
    if any(stalled.glob(f"{STALLED[1]}_4.retry*")) or (OUT / "relaxation.json").exists():
        if (stalled / "basis.json").exists() and not (stalled / "result.json").exists():
            for h in js.GRID:
                if h >= STALLED[1]:
                    recover(STALLED[0], h, 4)
    while True:
        try:
            # These additional controls are NOT evidence for the high-window gate.
            for c in comparisons():
                t.compute(c, BASE, "single_axis_controls")
            t.run()
            return
        except ArithmeticError as exc:
            item = exc.args[0] if exc.args else None
            if not isinstance(item, tuple) or len(item) != 3:
                raise
            recover(*item)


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
            t.cap()
        with js.lock(OUT / "worker.lock"):
            worker()
    elif not sys.argv[1:]:
        sys.exit(supervise())
    else:
        raise SystemExit("Run without arguments")
