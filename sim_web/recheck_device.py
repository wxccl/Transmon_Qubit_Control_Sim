"""Optional independent double-precision GPU check at the two archived peaks."""
from joint_scan import CONFIG, ROOT, case, check, dump, get_model
from joint_probe import config
from point_store import expect, memory_guard
from steady_cuda import cp, gpu_solve


def run():
    cp.get_default_memory_pool().set_limit(size=6 * 1024**3)
    report = []
    for c, h, p in [
        (case(2, 9, 10, 11, 9), 4699145428, 0.48911022766832074),
        (config(), 4698522046, 0.48881733458461246),
    ]:
        memory_guard(c, 8)
        expect(cp.cuda.runtime.memGetInfo()[0] > 7 * 1024**3, "insufficient free device memory")
        m = get_model(c)
        for phase in (0.5, float("nan")):
            try:
                gpu_solve(dict(m, phase_rad=phase), h, 8)
            except ValueError:
                continue
            raise RuntimeError("invalid phase accepted")
        point = gpu_solve(m, h, 8, maxiter=600)
        check(point, h, 8, c)
        expect(abs(point["mean"] - p) < 1.0e-7, "archived centre mismatch")
        report.append(dict(case=c, hz=h, point=point))
        print(c["ids"], h, point["mean"], flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    dump(ROOT / "runs/verified_peaks/device.json", report)


if __name__ == "__main__":
    run()
