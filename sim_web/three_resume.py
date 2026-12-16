"""Resume the frozen three-mode experiment. Increase iteration budget, never tolerance."""
import os
import subprocess
import sys
import time
import three_first as t
from three_first import js, psutil, OUT, status

BASE = (5, 6, 7, 5)
STALLED = ("m3d9l8k6b7", 4698350000, 4)


def comparisons():
    # At L=B+1 every larger L is redundant. Check the previous effective step.
    yield js.case(3, *BASE)
    for i, delta in enumerate((1, -1, 1, 1)):
        values = list(BASE)
        values[i] += delta
        yield js.case(3, *values)


def recover(tag, h, n):
    from steady_cuda import gpu_solve
    folder = OUT / "scans" / tag
    c = js.read(folder / "basis.json")
    js.expect(js.root(c) == folder and c == js.case(*(c[k] for k in "mdlkb")), "bad basis")
    js.bind(c)
    with js.lock(folder / "point-series.lock"):
        dest = folder / f"{h}_{n}.json"
        if dest.exists():
            return js.load_point(c, h, n)
        reasons = [js.read(f)["why"] for f in folder.glob(f"{h}_{n}.retry*")]
        js.expect("periodic iteration" in reasons, "not a GPU iteration failure")
        status("iteration_retry", case=c, hz=h, phases=n, maxiter=18000)
        js.store.memory_guard(c, n)
        started = time.time()
        tol = 2e-12
        row = gpu_solve(js.get_model(c), h, n, rtol=tol, maxiter=18000)
        js.check(row, h, n, c)
        js.expect(row["coherent_residual"] < 2e-9, "propagator error")
        row.update(seconds=time.time()-started, gpu=1, rtol=tol, maxiter=18000)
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
    if (OUT / "scans" / STALLED[0] / "basis.json").exists():
        if list((OUT / "scans" / STALLED[0]).glob("4698350000_4.retry*")):
            recover(*STALLED)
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
