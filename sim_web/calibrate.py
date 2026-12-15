"""Reproduce the five-mode spectroscopic calibration against Supplementary Table S2."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from model import build, prepare
from settings import BASE, MODES

KEYS = ("source_bare_ghz", "target_bare_ghz")
OBS = ("source_ghz", "target_ghz", "source_alpha_mhz", "target_alpha_mhz")
TARGET = np.array([4743.0, 4698.0, -237.0, -226.0])


def diagnostics(config, key):
    model = build({**config, "drive_mhz": 0.0, "phase_deg": 0.0}, MODES[key])
    spec = prepare(model, "ground")
    return {
        **spec,
        "modes": MODES[key],
        "line_ghz": model["metadata"]["frequencies_ghz"],
        "source_g_mhz": model["metadata"]["source_g_mhz"],
        "target_g_mhz": model["metadata"]["target_g_mhz"],
    }


def fit(base, *, fit_source_alpha=False):
    """Fit the two first transitions. Optionally fit the unambiguous source anharmonicity too."""
    keys = (*KEYS, "source_alpha_mhz") if fit_source_alpha else KEYS
    labels = ("10", "01", "20") if fit_source_alpha else ("10", "01")
    def residual(x):
        report = diagnostics({**base, **dict(zip(keys, x))}, "5")
        if min(report["overlaps"][k] for k in labels) < 0.8:
            raise ValueError("Ambiguous dressed-state assignment in calibration")
        pred = [report[k] * 1000 for k in OBS[:2]]
        if fit_source_alpha:
            pred.append(report["source_alpha_mhz"])
        return np.array(pred) - TARGET[:len(keys)]

    solution = least_squares(
        residual,
        [base[k] for k in keys],
        bounds=([4, 4, -400][:len(keys)], [5, 5, -50][:len(keys)]),
        x_scale="jac",
        diff_step=1e-5,
        xtol=1e-12,
        gtol=1e-11,
        ftol=1e-12,
    )
    if not solution.success or np.max(abs(solution.fun)) > 1e-5:
        raise RuntimeError("Five-mode static calibration failed")
    return dict(zip(keys, solution.x))


def calibration_report(base, fit_source_alpha=False):
    params = fit(base, fit_source_alpha=fit_source_alpha)
    obs = diagnostics({**base, **params}, "5")
    values = [obs[key] * (1000 if key.endswith("_ghz") else 1) for key in OBS]
    return dict(parameters=params, fitted=list(OBS[:len(params)]),
                residuals_mhz=dict(zip(OBS, np.subtract(values, TARGET))),
                overlaps=obs["overlaps"],
                ambiguous=[k for k in ("10", "01", "20", "02") if obs["overlaps"][k] < .8])


def main():
    with threadpool_limits(limits=1):
        parameters = fit(BASE)
        report = {
            "reference": "Song et al. (2025), Supplemental Table S2",
            "target_mhz": dict(zip(("source", "target", "source_alpha", "target_alpha"), TARGET)),
            "anchor": {
                "modes": MODES["5"],
                "levels": 4,
                "mode_states": 4,
                "joint": 4,
                "photons": 2,
            },
            "parameters": parameters,
        }
        for name, cfg in [("unfitted", BASE), ("calibrated", {**BASE, **parameters})]:
            report[name] = {k: diagnostics(cfg, k) for k in MODES}
            for k, diag in report[name].items():
                print(name, k, *[diag[x] for x in OBS], diag["target_given_source_ghz"])
        Path(__file__).with_name("calibration.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
