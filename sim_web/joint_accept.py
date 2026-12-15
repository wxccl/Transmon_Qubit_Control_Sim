import sys, time, json, math
import joint_scan as scan
from joint_scan import (
    expect,
    root,
    read_result,
    read,
    load_point,
    sha,
    refine,
    gate,
    pack,
    physics,
    LIMITS,
    METRICS,
    study,
    dump,
)


def replay(c):
    expect(read(scan.D / "protocol.json") == physics(), "protocol changed")
    f = root(c)
    r = read_result(c)
    expect(read(f / "basis.json") == c, "basis mismatch")
    rec = {}
    for p in f.glob("[0-9]*_*.json"):
        h, n = map(int, p.stem.split("_"))
        v = load_point(c, h, n)
        expect(v["coherent_residual"] < 2e-9, "coherent residual too large")
        expect(
            abs(math.hypot(v["v_i_uv"], v["v_q_uv"]) - v["amplitude_uv"]) < 1.0e-12,
            "voltage quadratures disagree",
        )
        rec[h, n] = v
    seen = set()

    def ev(h, n):
        seen.add((h, n))
        return rec[h, n]

    grid = [ev(h, 4) for h in scan.GRID]
    for name, field, sign in METRICS:
        x = refine(grid, field, sign, ev)
        expect(json.loads(json.dumps(x)) == r[name], "refinement did not replay")
    expect(len(rec) == r["count"] == len(seen), "missing or extra points")
    return dict(
        tag=c["tag"],
        grid=len(grid),
        n=len(rec),
        gpu=sum(v["gpu"] for v in rec.values()),
        time=sum(v["seconds"] for v in rec.values()),
        digest=sha((f / "result.json").read_bytes()),
        points=sha(json.dumps(list(sorted(rec.items())), sort_keys=True).encode()),
        residual=max(max(v["inner"], v["residual"]) for v in rec.values()),
        trace=max(v["trace_error"] for v in rec.values()),
        minimum=min(v["min_eig"] for v in rec.values()),
    )


def certify(spec):
    spec = list(spec)
    expect(read(scan.D / "protocol.json") == physics(), "protocol changed")
    z = gate(spec)
    s = pack(spec)
    expect(z["rows"] == z["required"], "incomplete study")
    out = {key: replay(c) for key, c in s["tasks"].items()}
    for key, ts in s["series"].items():
        cs = [s["tasks"][t] for t in ts]
        for a, b in zip(cs, cs[1:]):
            # Smallest common effective representation when there is only one photon mode.
            expect(a["ids"] == b["ids"] and a["dim"] < b["dim"], "non-nested mode IDs or dimensions")
            expect(a["d"] <= b["d"] and a["k"] <= b["k"], "decreasing local or joint cutoff")
            expect(
                min(a["l"] - 1, a["k"], a["b"]) <= min(b["l"] - 1, b["k"], b["b"]),
                "decreasing per-mode capacity",
            )
            expect(min(a["k"], a["b"]) <= min(b["k"], b["b"]), "decreasing photon limit")
    for name, keys in [*s["series"].items(), ("pooled", list(s["tasks"]))]:
        obj = z["pooled"] if name == "pooled" else z["axes"][name]
        for met, lim in LIMITS.items():
            rows = [read_result(s["tasks"][t])[met.lstrip("f")] for t in keys]
            vals = [r["hz" if met.startswith("f") else "value"] for r in rows]
            delta = max(abs(i - j) for i in vals for j in vals)
            if met in ("v", "dip"):
                delta /= min(vals)
            expect(obj["span"][met] == delta, "wrong span")
            expect(obj["good"][met] == (all(v["ok"] for v in rows) and delta <= lim), "wrong verdict")
    result = dict(
        time=time.time(), protocol=sha((scan.D / "protocol.json").read_bytes()), gate=z, results=out
    )
    dump(study(*spec) / "validated.json", result)
    print("Validated", spec, z["passed"], z["pooled"], sum(v["n"] for v in out.values()))
    return result


def require(spec):
    spec = list(spec)
    z = read(study(*spec) / "validated.json")
    expect(read(scan.D / "protocol.json") == physics(), "protocol changed")
    expect(z["protocol"] == sha((scan.D / "protocol.json").read_bytes()), "protocol mismatch")
    expect(z["gate"]["spec"] == spec and z["gate"]["passed"], "study not certified")
    tasks = pack(spec)["tasks"]
    expect(set(z["results"]) == set(tasks), "missing case")
    for tag, c in tasks.items():
        actual = replay(c)
        for key in ("points", "digest", "n"):
            expect(actual[key] == z["results"][tag][key], f"changed {tag} {key}")
    expect(gate(spec) == z["gate"], "gating result changed")
    return z


if __name__ == "__main__":
    certify(list(map(int, sys.argv[1:])))
