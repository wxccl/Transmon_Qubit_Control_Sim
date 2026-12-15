"""Local UI server. Start with python sim_web/server.py --open."""
import argparse
from functools import lru_cache
import json
import re
import subprocess
import sys
import threading
import uuid
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.serving import make_server
from settings import DEFAULT, FIELDS, MODES, RUNS, validate, VERSION, MAX_DIM, PRESETS

HERE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = 24_000
lock = threading.Lock()
active = None


@app.before_request
def local_only():
    if request.host.split(":")[0] not in {"localhost", "127.0.0.1"}:
        abort(403)
    if request.method == "POST" and request.headers.get("Origin") not in (
        None,
        request.host_url.rstrip("/"),
    ):
        abort(403)


@app.get("/")
def home():
    return send_file(HERE / "static/index.html")


STUDY = HERE.parent / "runs" / "steady_verified_v2"


@app.get("/convergence/")
def convergence():
    response = send_file(HERE / "static" / "convergence.html")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/convergence/<name>")
def convergence_data(name):
    if name not in {
        "data.js",
        "summary.csv",
        "observations.csv",
        "progress.json",
        "protocol.json",
        "results.zip",
    }:
        abort(404)
    if not (STUDY / name).is_file():
        abort(404)
    response = send_file(STUDY / name, conditional=False, as_attachment=name.endswith((".csv", ".zip")))
    response.headers["Cache-Control"] = "no-store"
    return response


@lru_cache(maxsize=1)
def source_calibration():
    from calibrate import calibration_report
    from settings import BASE
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return calibration_report(BASE, fit_source_alpha=True)


@app.get("/api/settings")
def settings():
    calibration = json.loads((HERE / "calibration.json").read_text(encoding="utf8"))
    return jsonify(
        simulation=DEFAULT,
        fields=FIELDS,
        modes=MODES,
        calibration=calibration,
        source_calibration=source_calibration(),
        version=VERSION,
        max_dim=MAX_DIM,
        convergence="/convergence/",
        presets=PRESETS,
    )


@app.post("/api/runs")
def start():
    global active
    payload = request.get_json()
    try:
        validate(payload)
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    with lock:
        if active is not None and active.poll() is None:
            return jsonify(error="已有模拟正在计算，请等待当前任务结束。"), 409
        rid = uuid.uuid4().hex
        folder = RUNS / rid
        folder.mkdir(parents=True)
        (folder / "input.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (folder / "status.json").write_text(
            json.dumps(
                dict(
                    state="running",
                    message="正在准备本地求解器",
                    done=0,
                    total=len(payload["simulation"]["modes"]),
                ),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with (folder / "worker.log").open("wb") as log:
            active = subprocess.Popen(
                [sys.executable, "-B", str(HERE / "solve.py"), str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        threading.Thread(target=watch, args=(active, folder), daemon=True).start()
    return jsonify(id=rid), 202


def watch(process, folder):
    code = process.wait()
    path = folder / "status.json"
    if json.loads(path.read_text(encoding="utf-8")).get("state") == "running":
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(state="error", message=f"求解进程提前退出（退出码 {code}）。请检查 worker.log。"),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(path)


@app.get("/api/runs/<rid>/<kind>")
def output(rid, kind):
    if not re.fullmatch(r"[0-9a-f]{32}", rid) or kind not in {"status", "result", "download"}:
        abort(404)
    folder = RUNS / rid
    if not (folder / "status.json").is_file():
        abort(404)
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if kind == "status":
        response = jsonify(status)
        response.headers["Cache-Control"] = "no-store"
        return response
    if status["state"] != "done":
        return jsonify(error="结果尚未就绪。"), 409
    name = {"status": "status.json", "result": "result.json", "download": "data.zip"}[kind]
    response = send_file(
        folder / name,
        as_attachment=kind == "download",
        download_name="duffing-run-" + rid[:8] + ".zip" if kind == "download" else name,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.open:
        url = f"http://127.0.0.1:{args.port}/"
        try:
            with build_opener(ProxyHandler({})).open(url + "api/settings", timeout=1) as existing:
                settings_data = json.load(existing)
            if (
                settings_data.get("modes") == MODES
                and settings_data.get("version") == VERSION
                and settings_data.get("convergence") == "/convergence/"
                and settings_data.get("source_calibration")
            ):
                webbrowser.open(url)
                sys.exit(0)
        except (OSError, URLError, ValueError):
            pass
    server = make_server("127.0.0.1", args.port, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(url, flush=True)
    if args.open:
        webbrowser.open(url)
    server.serve_forever()
