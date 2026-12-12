"""One isolated process per request. Historical simulation directories stay read-only."""
import csv
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path

from settings import MODES, validate, VERSION, MAX_DIM

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def simulate(folder):
    import numpy as np
    from model import build, prepare
    from basis import dimension
    from threadpoolctl import threadpool_limits
    import propagate
    from spectrum import scan

    payload = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    cfg = validate(payload)
    s = payload["simulation"]
    options = dict(
        levels=s["levels"],
        bus_levels=s["mode_states"],
        total_cutoff=s["joint"],
        field_cap=s["photons"],
        max_dimension=MAX_DIM,
    )
    results = []
    with threadpool_limits(limits=1):
        for i, key in enumerate(s["modes"]):
            ids = MODES[key]

            def progress(message, fraction=0):
                save(
                    folder / "status.json",
                    dict(
                        state="running", message=message, done=i + fraction, total=len(s["modes"])
                    ),
                )

            progress(f"正在构建 {key} 模电路与电压算符")
            dim = dimension(len(ids), s["levels"], s["mode_states"], s["joint"], s["photons"])
            if dim > MAX_DIM:
                raise ValueError(f"{key} 模配置产生 {dim} 个基矢，超出交互求解上限 {MAX_DIM}。请减小截断或减少模式。")
            model = build(cfg, ids, **options)
            spec = prepare(model, s["initial"])
            overlap = spec["overlaps"][model["metadata"]["initial_label"]]
            fd = s["frequency"]
            spectrum = None
            if s["sweep"]:
                spectrum = scan(model, s, lambda msg, p: progress(f"{key} 模 · {msg}", p))
                save(folder / ("spectrum" + key + ".json"), spectrum)
                with (folder / ("spectrum" + key + ".csv")).open(
                    "w", newline="", encoding="utf8"
                ) as fp:
                    writer = csv.DictWriter(fp, fieldnames=list(spectrum["points"][0]))
                    writer.writeheader()
                    writer.writerows(spectrum["points"])
                if spectrum["peak_hz"] is not None:
                    fd = spectrum["peak_hz"] / 1e9
            progress(f"正在演化 {key} 模的 {dim} 维量子态并核对前 4 纳秒", 0.95 if s["sweep"] else 0.15)
            r = propagate.run(
                fd,
                model,
                stop_ns=s["duration"] * 1000,
                trajectory_cycle_stride=4,
                phase_count=8,
                front_ns=4,
                front_step_ns=0.01,
                max_step_ns=0.003,
                rtol=1e-11,
                result_dir=folder,
                label="mode" + key,
                verbose=False,
            )
            if (
                r["trajectory_check"]["max_raw_norm_drift"] >= 1e-6
                or r["monodromy_unitarity_max_entry"] >= 1e-8
                or r["front_check"]["state_error_vs_periodic"] >= 1e-7
            ):
                raise ArithmeticError("演化精度检查未通过。")
            with np.load(r["trajectory_file"]) as z:
                t = z["cycle_times_ns"] / 1000
                p = z["target_Pexc_cycle_average"]
                first = z["target_P1_cycle_average"]
                leak = z["target_leak_cycle_average"]
                if np.max(abs(p - first - leak)) > 1e-10:
                    raise ArithmeticError("布居校验失败")
                v = z["target_voltage_envelope_v"] * 1e6
                tf = z["front_times_ns"]
                dp = z["front_delta_target_Pexc"]
                dp1 = z["front_target_P1"] - z["front_off_target_P1"]
                dleak = z["front_target_leak"] - z["front_off_target_leak"]
                dv = z["front_delta_target_voltage_v"] * 1e6
            for name, names, cols in [
                (
                    "time",
                    (
                        "time_us",
                        "target_non_ground_cycle_mean",
                        "target_voltage_envelope_uV",
                        "target_p1_mean",
                        "target_leak_mean",
                    ),
                    (t, p, v, first, leak),
                ),
                (
                    "front",
                    (
                        "time_ns",
                        "signed_delta_target_non_ground",
                        "signed_delta_target_voltage_uV",
                        "signed_delta_target_p1",
                        "signed_delta_target_leak",
                    ),
                    (tf, dp, dv, dp1, dleak),
                ),
            ]:
                with (folder / (name + key + ".csv")).open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    writer = csv.writer(stream)
                    writer.writerow(names)
                    writer.writerows(zip(*cols))
            results.append(
                dict(
                    model=key,
                    modes=ids,
                    dimension=dim,
                    frequency=fd,
                    static=spec,
                    spectrum=spectrum,
                    circuit=model["metadata"],
                    mean=r["target_Pexc_on_mean"],
                    mean_p1=r["mean_observables"]["target_P1"],
                    mean_leak=r["mean_observables"]["target_leak"],
                    first=first.tolist(),
                    leakage=leak.tolist(),
                    initial_probability=r["target_Pexc_off"],
                    overlap=overlap,
                    max_probability=float(max(p)),
                    peak_voltage=float(max(v)),
                    norm_error=r["trajectory_check"]["max_raw_norm_drift"],
                    front_agreement=r["front_check"]["moment_error_vs_periodic"]["target_Pexc"],
                    count=r["geometric_sample_count"],
                    time=t.tolist(),
                    probability=p.tolist(),
                    voltage=v.tolist(),
                    front_time=tf.tolist(),
                    front_probability=dp.tolist(),
                    front_voltage=dv.tolist(),
                )
            )
    shared = cfg
    save(
        folder / "circuit.json",
        {
            "shared": shared,
            "evolution_frequencies_GHz": {m["model"]: m["frequency"] for m in results},
        },
    )
    save(folder / "result.json", dict(version=VERSION, input=payload, models=results))
    with zipfile.ZipFile(folder / "data.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("input.json", "circuit.json", "result.json"):
            archive.write(folder / name, name)
        for path in sorted(folder.glob("spectrum*.json")):
            archive.write(path, path.name)
        for path in sorted(folder.glob("*.csv")):
            archive.write(path, path.name)
    save(
        folder / "status.json",
        dict(state="done", message="模拟完成", done=len(results), total=len(results)),
    )


if __name__ == "__main__":
    run_dir = Path(sys.argv[1]).resolve()
    try:
        simulate(run_dir)
    except Exception as exc:
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        save(
            run_dir / "status.json",
            dict(state="error", message=str(exc) or "配置未通过电路一致性检查，请检查器件参数。"),
        )
        sys.exit(1)
