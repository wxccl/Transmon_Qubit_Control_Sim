"""Laboratory-frame periodic propagation in a fixed finite subspace.

The caller supplies a Hermitian H/h (GHz), the physical cosine perturbation
(GHz), target voltage (V) and an identified stationary state of the undriven
circuit. No ramp, clipping, renormalization or rotating-wave approximation.
"""
from __future__ import annotations
from pathlib import Path

import hashlib
import json
import math
import time
import numpy as np
from sampling import phase_counts as shared_phase_counts
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.sparse import csr_matrix, diags, eye, issparse

VERSION = "physical-cosine-grid-v2"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError("Unsupported JSON value: " + type(v).__name__)

    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf8"
    )


def _matrix(value, dim, name):
    a = csr_matrix(value, dtype=complex)
    if a.shape != (dim, dim) or not np.all(np.isfinite(a.data)):
        raise ValueError(name + " has an invalid shape or nonfinite entry")
    residue = a - a.getH()
    error = float(max(abs(residue.data), default=0.0))
    scale = max(1.0, float(max(abs(a.data), default=0.0)))
    if error > 2e-12 * scale:
        raise ValueError(name + " is not Hermitian; defect=" + str(error))
    return a


def _diagonal(value, dim, name):
    if issparse(value) or np.asarray(value).ndim == 2:
        a = _matrix(value, dim, name)
        d = a.diagonal()
        residual = a - diags(d)
        if max(abs(residual.data), default=0.0) > 1e-13:
            raise ValueError(name + " must be a diagonal effect")
    else:
        d = np.asarray(value, dtype=complex)
        if d.shape != (dim,):
            raise ValueError(name + " has an invalid diagonal")
    if not np.all(np.isfinite(d)) or max(abs(d.imag), default=0.0) > 1e-13:
        raise ValueError(name + " must have a finite real diagonal")
    return d.real


def _fingerprint(hamiltonian, drive_cos, explicit_v, voltage, initial, diagonals):
    digest = hashlib.sha256()
    for a in (hamiltonian, drive_cos, voltage):
        for x in (a.data, a.indices, a.indptr, np.array(a.shape, dtype=np.int64)):
            digest.update(np.ascontiguousarray(x).tobytes())
    digest.update(np.ascontiguousarray(initial).tobytes())
    digest.update(np.float64(explicit_v).tobytes())
    for name in sorted(diagonals):
        digest.update(name.encode("utf8"))
        digest.update(np.ascontiguousarray(diagonals[name]).tobytes())
    return digest.hexdigest()


def geom_sum(r, first, count):
    """Sum r**k, k=first..first+count-1 without replacing |r| by one."""
    r = np.asarray(r, dtype=complex)
    if count <= 0:
        return np.zeros_like(r)
    lr = np.log(r)
    denominator = np.expm1(lr)
    result = np.empty_like(r)
    near = abs(denominator) <= 1e-16
    result[~near] = np.exp(first * lr[~near]) * np.expm1(count * lr[~near]) / denominator[~near]
    result[near] = count * np.exp(first * lr[near])
    return result


def run(
    fd,
    mod,
    stop_ns=6000.0,
    phase_count=8,
    front_ns=4.0,
    trajectory=True,
    trajectory_cycle_stride=1,
    front_step_ns=0.001,
    max_step_ns=0.002,
    rtol=2e-11,
    result_dir=None,
    label=None,
    force=False,
    coefficient_discard_bound=0.0,
    wall_time_limit_s=None,
    verbose=True,
):
    """Run one frequency and save raw moments and finite-time means.

    H/h = H_ghz + drive_cos_ghz cos(2 pi fd t), in GHz.
    The physical drive includes induced terms at the target and on the line.

    The returned mean is the exact geometric sum on the stated phase grid
    0 <= t < stop_ns. It is a finite-time phase-grid mean, not a steady state.
    State trajectories are laboratory-frame carrier-phase samples. With
    stride=1 they contain every phase of every cycle; larger strides produce
    explicitly documented gaps and must not be plotted as a continuous carrier.
    """
    started = time.perf_counter()
    fd = float(fd)
    stop_ns = float(stop_ns)
    if fd <= 0 or stop_ns <= 0 or phase_count < 2 or int(phase_count) != phase_count:
        raise ValueError("Positive frequency/time and integral phase_count>=2 required")
    phase_count = int(phase_count)
    trajectory_cycle_stride = int(trajectory_cycle_stride)
    if trajectory_cycle_stride < 1:
        raise ValueError("trajectory_cycle_stride must be positive")
    dim = int(mod.get("dimension", mod["H_ghz"].shape[0]))
    H = _matrix(mod["H_ghz"], dim, "H_ghz")
    A = _matrix(mod["drive_cos_ghz"], dim, "drive_cos_ghz")
    V = _matrix(mod["target_voltage_v"], dim, "target_voltage_v")
    diagonals = {key: _diagonal(value, dim, key) for key, value in mod["diagops"].items()}
    if "target_P0" not in diagonals or "target_Pexc" not in diagonals:
        raise ValueError("Independent target_P0 and target_Pexc diagonal effects required")
    diagonals["norm"] = np.ones(dim)
    effect_sum_error = float(np.max(abs(diagonals["target_P0"] + diagonals["target_Pexc"] - 1)))
    if effect_sum_error > 1e-13:
        raise ValueError("Target ground/non-ground effects are not complementary")
    initial = np.asarray(mod["initial_state"], dtype=complex).copy()
    e0 = float(mod["initial_energy_ghz"])
    if initial.shape != (dim,) or not np.all(np.isfinite(initial)):
        raise ValueError("Invalid initial eigenstate")
    initial_norm = float(np.vdot(initial, initial).real)
    if abs(initial_norm - 1) > 1e-9:
        raise ValueError("Initial state is not normalized; no hidden normalization performed")
    initial_residual = float(np.linalg.norm(H @ initial - e0 * initial))
    model_metadata = mod.get("metadata")
    if initial_residual > 1e-9:
        raise ValueError("Input is not a stationary state")
    fingerprint = _fingerprint(H, A, mod["target_voltage_explicit_cosine_v"], V, initial, diagonals)
    signature = dict(
        version=VERSION,
        fd_ghz=fd,
        stop_ns=stop_ns,
        phase_count=phase_count,
        front_ns=float(front_ns),
        front_step_ns=float(front_step_ns),
        trajectory=bool(trajectory),
        trajectory_cycle_stride=trajectory_cycle_stride,
        max_step_ns=float(max_step_ns),
        rtol=float(rtol),
        coefficient_discard_bound=float(coefficient_discard_bound),
        model_fingerprint=fingerprint,
        runner_sha256=_sha(__file__),
    )
    result_dir = Path(result_dir) if result_dir is not None else None
    if result_dir is not None:
        result_dir.mkdir(parents=True, exist_ok=True)
    elif trajectory or front_ns:
        raise ValueError("trajectory needs an output directory")
    if label is None:
        label = f"D{dim}_f{fd}_{fingerprint[:10]}"
    destination = result_dir / (label + ".json") if result_dir else None
    if destination and destination.exists() and not force:
        previous = json.loads(destination.read_text(encoding="utf8"))
        if previous.get("signature") == signature and previous.get("complete"):
            return previous
        raise FileExistsError(
            "Existing result has a different protocol/model; use a new label or force explicitly"
        )

    def check_deadline():
        if wall_time_limit_s is not None and time.perf_counter() - started > wall_time_limit_s:
            raise TimeoutError("Per-frequency wall-clock limit reached")

    if verbose:
        print(json.dumps({"start": label, "dimension": dim, "fd_ghz": fd}), flush=True)
    h = 2 * np.pi * (H - e0 * eye(dim, format="csr"))
    DA = 2 * np.pi * A
    omega = 2 * np.pi * fd
    period = 1 / fd

    def action(t, p):
        check_deadline()
        return -1j * (h @ p + np.cos(omega * t) * (DA @ p))

    def rhs_matrix(t, p):
        return action(t, p.reshape(dim, dim)).ravel()

    offsets = np.arange(phase_count, dtype=float) * period / phase_count
    events = np.r_[offsets, period]
    phase_start = time.perf_counter()
    solution = solve_ivp(
        rhs_matrix,
        (0, period),
        np.eye(dim, dtype=complex).ravel(),
        method="DOP853",
        rtol=rtol,
        atol=rtol * 0.01,
        max_step=max_step_ns,
        t_eval=events,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    F = solution.y[:, -1].reshape(dim, dim)
    eigenvalues, W = eig(F, check_finite=False)
    coefficients = np.linalg.solve(W, initial)
    unitarity_entry = float(np.max(abs(F.conj().T @ F - np.eye(dim))))
    modulus_error = float(max(abs(abs(eigenvalues) - 1), default=0.0))
    discarded_bound = 0.0
    if coefficient_discard_bound > 0:
        order = np.argsort(abs(coefficients) * np.linalg.norm(W, axis=0))
        costs = abs(coefficients[order]) * np.linalg.norm(W[:, order], axis=0)
        discarded = order[np.cumsum(costs) <= coefficient_discard_bound]
        keep = np.ones(dim, dtype=bool)
        keep[discarded] = False
        discarded_bound = float(np.sum(costs[: len(discarded)]))
        eigenvalues = eigenvalues[keep]
        W = W[:, keep]
        coefficients = coefficients[keep]
    active = len(coefficients)
    ratio = eigenvalues.conj()[:, None] * eigenvalues[None, :]
    weights = coefficients.conj()[:, None] * coefficients[None, :]
    totals = {key: 0.0 for key in diagonals}
    total_voltage = 0.0
    sample_count = 0
    phases = []
    phase_counts = []
    counts = shared_phase_counts(fd, stop_ns, phase_count)
    for i, offset in enumerate(offsets):
        check_deadline()
        P = solution.y[:, i].reshape(dim, dim)
        PW = P @ W
        count = int(counts[i])
        S = geom_sum(ratio, 0, count) * weights
        density_diagonal = np.sum((PW @ S.T) * PW.conj(), axis=1).real
        for key, d in diagonals.items():
            totals[key] += float(d @ density_diagonal)
        total_voltage += float(np.sum(S * (PW.conj().T @ (V @ PW))).real)
        sample_count += count
        phase_counts.append(count)
        phases.append(PW)
    means = {key: value / sample_count for key, value in totals.items()}
    means["target_voltage_operator_v"] = total_voltage / sample_count
    means["target_voltage_v"] = means["target_voltage_operator_v"] + float(
        mod["target_voltage_explicit_cosine_v"] * (counts @ np.cos(omega * offsets)) / sample_count
    )
    off = {key: float(np.vdot(initial, d * initial).real) for key, d in diagonals.items()}
    off["target_voltage_v"] = float(np.vdot(initial, V @ initial).real)
    periodic_seconds = time.perf_counter() - phase_start
    arrays = {}
    trajectory_checks = {}
    if trajectory:
        records = {key: [] for key in diagonals}
        records["target_voltage_v"] = []
        times = []
        for offset, count, PW in zip(offsets, phase_counts, phases):
            k = np.arange(0, count, trajectory_cycle_stride, dtype=np.int64)
            t = offset + k * period
            times.append(t)
            outputs = {key: np.empty(len(k)) for key in records}
            for first in range(0, len(k), 256):
                check_deadline()
                ix = slice(first, min(first + 256, len(k)))
                c = eigenvalues[:, None] ** k[ix][None, :] * coefficients[:, None]
                psi = PW @ c
                probability = abs(psi) ** 2
                for key, d in diagonals.items():
                    outputs[key][ix] = d @ probability
                outputs["target_voltage_v"][ix] = np.sum(psi.conj() * (V @ psi), axis=0).real
            for key in records:
                records[key].append(outputs[key])
        tt = np.concatenate(times)
        order = np.argsort(tt, kind="stable")
        tt = tt[order]
        arrays["times_ns"] = tt
        for key, parts in records.items():
            arrays[key] = np.concatenate(parts)[order]
        explicit = mod["target_voltage_explicit_cosine_v"]
        arrays["target_voltage_v"] += explicit * np.cos(omega * tt)
        if phase_count >= 4:
            complete = min(len(part) for part in records["target_voltage_v"])
            voltage_phase = np.stack(
                [part[:complete] for part in records["target_voltage_v"]], axis=1
            )
            voltage_phase += explicit * np.cos(2 * np.pi * np.arange(phase_count) / phase_count)
            fundamental = (
                2
                / phase_count
                * (voltage_phase @ np.exp(-2j * np.pi * np.arange(phase_count) / phase_count))
            )
            cycles = np.arange(complete) * trajectory_cycle_stride
            arrays["cycle_times_ns"] = cycles * period + period / 2
            arrays["target_voltage_carrier_i_v"] = fundamental.real
            arrays["target_voltage_carrier_q_v"] = -fundamental.imag
            arrays["target_voltage_envelope_v"] = abs(fundamental)
            arrays["target_Pexc_cycle_average"] = np.mean(
                np.stack([part[:complete] for part in records["target_Pexc"]], axis=1), axis=1
            )
        arrays["delta_target_Pexc"] = arrays["target_Pexc"] - off["target_Pexc"]
        arrays["delta_target_voltage_v"] = arrays["target_voltage_v"] - off["target_voltage_v"]
        trajectory_checks = dict(
            sample_count=len(tt),
            cycle_stride=trajectory_cycle_stride,
            continuous_phase_grid=bool(trajectory_cycle_stride == 1),
            voltage_envelope_definition="Magnitude of 2/Nphase sum of laboratory voltage at carrier phases times exp(-i*phase); not raw instantaneous voltage",
            max_raw_norm_drift=float(max(abs(arrays["norm"] - 1), default=0.0)),
            max_probability_sum_minus_norm=float(
                max(abs(arrays["target_P0"] + arrays["target_Pexc"] - arrays["norm"]), default=0.0)
            ),
        )
        if trajectory_cycle_stride == 1:
            trajectory_checks["mean_vs_geometric_max_difference"] = float(
                max(abs(np.mean(arrays[key]) - means[key]) for key in diagonals)
            )
    front_checks = {}
    if front_ns > 0:
        front_ns = float(front_ns)
        steps = int(math.ceil(front_ns / front_step_ns))
        front = np.linspace(0, front_ns, steps + 1)
        selected_cycles = np.unique(np.linspace(0, max(0, int(front_ns / period)), 5, dtype=int))
        pairs = [
            (int(k), i, float(k * period + offset))
            for k in selected_cycles
            for i, offset in enumerate(offsets)
            if k * period + offset <= front_ns
        ]
        check_times = np.array([p[2] for p in pairs])
        evaluation = np.unique(np.r_[front, check_times])
        direct = solve_ivp(
            action,
            (0, front_ns),
            initial,
            method="DOP853",
            rtol=rtol * 0.2,
            atol=rtol * 0.002,
            max_step=min(max_step_ns, front_step_ns),
            t_eval=evaluation,
        )

        def rhs_off(t, p):
            check_deadline()
            return -1j * (h @ p)

        direct_off = solve_ivp(
            rhs_off,
            (0, front_ns),
            initial,
            method="DOP853",
            rtol=rtol * 0.2,
            atol=rtol * 0.002,
            max_step=min(max_step_ns, front_step_ns),
            t_eval=front,
        )
        if not direct.success or not direct_off.success:
            raise RuntimeError("Independent front integration failed")
        psi = direct.y[:, np.searchsorted(evaluation, front)]
        arrays["front_times_ns"] = front
        for key, d in diagonals.items():
            arrays["front_" + key] = d @ (abs(psi) ** 2)
            arrays["front_off_" + key] = d @ (abs(direct_off.y) ** 2)
        arrays["front_target_voltage_v"] = np.sum(psi.conj() * (V @ psi), axis=0).real
        arrays["front_target_voltage_v"] += mod["target_voltage_explicit_cosine_v"] * np.cos(
            omega * front
        )
        arrays["front_off_target_voltage_v"] = np.sum(
            direct_off.y.conj() * (V @ direct_off.y), axis=0
        ).real
        arrays["front_delta_target_Pexc"] = (
            arrays["front_target_Pexc"] - arrays["front_off_target_Pexc"]
        )
        arrays["front_delta_target_voltage_v"] = (
            arrays["front_target_voltage_v"] - arrays["front_off_target_voltage_v"]
        )
        state_error = 0.0
        moment_error = {key: 0.0 for key in ("target_Pexc", "target_voltage_v")}
        for k, i, t in pairs:
            reconstructed = phases[i] @ (eigenvalues**k * coefficients)
            reference = direct.y[:, np.searchsorted(evaluation, t)]
            state_error = max(state_error, float(np.linalg.norm(reconstructed - reference)))
            for key in moment_error:
                if key == "target_voltage_v":
                    value = np.vdot(reconstructed, V @ reconstructed).real
                    expected = np.vdot(reference, V @ reference).real
                else:
                    value = np.vdot(reconstructed, diagonals[key] * reconstructed).real
                    expected = np.vdot(reference, diagonals[key] * reference).real
                moment_error[key] = max(moment_error[key], float(abs(value - expected)))
        front_checks = dict(
            independent_direct_propagation=True,
            samples=steps + 1,
            raw_response_no_clipping=True,
            state_error_vs_periodic=state_error,
            moment_error_vs_periodic=moment_error,
            on_nfev=int(direct.nfev),
            off_nfev=int(direct_off.nfev),
            max_raw_norm_drift=float(max(abs(arrays["front_norm"] - 1))),
            max_off_Pexc_drift=float(
                max(abs(arrays["front_off_target_Pexc"] - off["target_Pexc"]))
            ),
        )
    check_deadline()
    arrays_path = None
    if arrays:
        arrays_path = result_dir / (label + ".npz")
        np.savez_compressed(
            arrays_path,
            **arrays,
            off_target_Pexc=np.array(off["target_Pexc"]),
            off_target_voltage_v=np.array(off["target_voltage_v"]),
        )
    result = dict(
        complete=True,
        signature=signature,
        dimension=dim,
        model_metadata=model_metadata,
        source_only=True,
        source_port="physical capacitive port",
        fd_ghz=fd,
        rise_ns=0.0,
        turn_off_time_ns=None,
        initial_state_continuous_in_charge_gauge=True,
        initial_norm=initial_norm,
        initial_eigenstate_residual_GHz=initial_residual,
        mean_interval_ns=[0.0, stop_ns],
        mean_definition="Arithmetic mean via a geometric series on the specified finite carrier-phase grid; not a steady state",
        phase_grid_count=phase_count,
        geometric_sample_count=sample_count,
        mean_observables=means,
        off_observables=off,
        target_Pexc_on_mean=means["target_Pexc"],
        target_Pexc_off=off["target_Pexc"],
        delta_Pexc_mean=means["target_Pexc"] - off["target_Pexc"],
        probability_sum_minus_norm_mean=means["target_P0"] + means["target_Pexc"] - means["norm"],
        probability_effect_sum_max_error=effect_sum_error,
        monodromy_unitarity_max_entry=unitarity_entry,
        eigenvalue_modulus_max_error=modulus_error,
        period_nfev=int(solution.nfev),
        periodic_active_states=active,
        coefficient_discard_triangle_bound=discarded_bound,
        norms_never_divided_out=True,
        probabilities_never_clipped=True,
        trajectory_check=trajectory_checks,
        front_check=front_checks,
        trajectory_file=str(arrays_path.resolve()) if arrays_path else None,
        trajectory_sha256=_sha(arrays_path) if arrays_path else None,
        periodic_and_mean_seconds=periodic_seconds,
        elapsed_seconds=time.perf_counter() - started,
        quality="Finite supplied parent only; local levels, field occupation, phase quadrature, mode and spatial cutoffs require independent controls",
    )
    if destination:
        _json(destination, result)
    if verbose:
        print(
            json.dumps(
                {
                    "complete": label,
                    "seconds": result["elapsed_seconds"],
                    "target_Pexc_mean": result["target_Pexc_on_mean"],
                    "dimension": dim,
                }
            ),
            flush=True,
        )
    return result
