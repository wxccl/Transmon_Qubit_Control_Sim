"""Check all extrema on an interlaced 25 kHz grid without replacing the 50 kHz result."""
import joint_scan as js
from convergence import GRID, LO, HI, STEP, CASES, METRICS, refine
from extend_convergence import EXTRA

NEW = list(range(LO + STEP // 2, HI, STEP))
ALL = sorted(NEW + GRID)


def compare(ev):
    grids = [[ev(f, 4) for f in grid] for grid in (GRID, ALL)]
    out = {}
    for name, field, sign in METRICS:
        old, new = [refine(grid, field, sign, ev) for grid in grids]
        diff = new["hz"] - old["hz"]
        tolerance = 1e-6 if name == "p" else max(1e-10, 1.0e-4 * abs(old["value"]))
        out[name] = dict(
            old=old,
            fine=new,
            delta_hz=diff,
            compatible=bool(
                old["ok"]
                and new["ok"]
                and abs(diff) <= 1000
                and abs(old["value"] - new["value"]) <= tolerance
            ),
        )
    return out


def run(tag):
    # Separate directory: supplemental samples must not affect the parent replay.
    c = dict((CASES | EXTRA)[tag], tag="mesh_" + tag)
    js.bind(c)
    with js.lock(js.root(c) / "mesh.lock"):
        result = compare(lambda h, n: js.point(c, h, n, "cpu"))
        js.dump(js.root(c) / "comparison.json", result)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=list(CASES | EXTRA))
    print(run(p.parse_args().tag))
