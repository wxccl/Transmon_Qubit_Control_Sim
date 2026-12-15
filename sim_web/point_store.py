"""Bind a periodic result to its actual physical input and solver, independently of its path."""
import hashlib
import json
import math
import psutil
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from basis import dimension

FIELDS = ("m", "d", "l", "k", "b", "dim", "ids")


def expect(condition, message):
    if not condition:
        raise ValueError(str(message))


def validate(c, cfg):
    ids = c["ids"]
    expect(isinstance(ids, (list, tuple)), "mode ids required")
    expect(
        all(type(v) is int and v > 0 for v in [*(c[k] for k in FIELDS[:-1]), *ids]), "invalid basis inputs"
    )
    expect(len(ids) == c["m"] == len(set(ids)), "duplicate or missing mode")
    expect(min(c["d"], c["l"]) >= 2, "each oscillator needs at least two states")
    expect(dimension(*(c[k] for k in "mdlkb")) == c["dim"], "wrong basis dimension")
    for i in ids:
        for key in (f"f{i}_ghz", f"gs{i}_mhz", f"gt{i}_mhz"):
            expect(key in cfg and math.isfinite(cfg[key]), "missing or nonfinite " + key)
        expect(cfg[f"f{i}_ghz"] > 0, "invalid mode frequency")
    expect(cfg["phase_deg"] == 0, "periodic solver requires zero drive phase")


def memory_guard(c, n, workers=1):
    # Conservative planning guard, not a Windows-wide hard memory cap.
    mem = psutil.virtual_memory()
    expect(type(workers) is int and workers > 0, "invalid worker count")
    if mem.available - 0.30 * mem.total < workers * (2**28 + c["dim"] ** 2 * (560 + 120 * n)):
        raise MemoryError("Insufficient headroom for the 70% RAM budget")


def digest(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=None)
def implementation(name):
    return hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()


def identity(c, cfg, loss, h, n, gpu=False):
    validate(c, cfg)
    expect(type(h) is int and h > 0 and type(n) is int and n >= 2 and n % 2 == 0, "invalid sample")
    files = (
        "basis.py",
        "point_store.py",
        "model.py",
        "steady.py",
        "convergence.py",
        "joint_scan.py",
        "check_steady.py",
    )
    if gpu:
        files += ("steady_cuda.py",)
    selected = {k: c[k] for k in FIELDS}
    return digest(
        dict(
            schema=2,
            basis=selected,
            device=cfg,
            loss=asdict(loss),
            hz=h,
            n=n,
            solver={name: implementation(name) for name in files},
        )
    )


def wrap(result, key):
    return dict(key=key, checksum=digest(result), value=result)


def unwrap(record, key):
    expect(
        isinstance(record, dict) and record.get("key") == key, "cache identity mismatch or legacy record"
    )
    expect(record.get("checksum") == digest(record["value"]), "result changed")
    return record["value"]
