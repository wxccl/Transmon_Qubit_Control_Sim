"""Periodic state of the driven Duffing model with specified local Markovian losses.

No Hamiltonian rotating-wave approximation. Frequencies in GHz. Dissipative rates
in inverse microseconds. The half-period in the rotating frame is 0.0005/f.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse import csr_matrix, diags
from basis import _restricted_one


@dataclass(frozen=True)
class Loss:
    source_t1: float = 41.6
    target_t1: float = 59.0
    source_t2: float = 7.93
    target_t2: float = 8.30
    mode15_t1: float = 4.11
    other_rate_scale: float = 1.0
    equal_q: bool = True


def baths(m, loss):
    md = m["metadata"]
    rates = np.array(
        [
            1 / loss.source_t1,
            *[
                (1 if k == 15 else loss.other_rate_scale)
                * (f / 4.586 if loss.equal_q else 1)
                / loss.mode15_t1
                for k, f in zip(md["mode_indices"], md["frequencies_ghz"])
            ],
            1 / loss.target_t1,
        ]
    )
    phi = [1 / loss.source_t2 - 0.5 * rates[0], 1 / loss.target_t2 - 0.5 * rates[-1]]
    if min(phi) < 0 or min(rates) <= 0 or not np.isfinite([*rates, *phi]).all():
        raise ValueError("Invalid decay rates or T2 > 2*T1")
    st = m["states"]
    ops = []
    widths = st @ rates
    baseline = -0.5 * (widths[:, None] + widths[None, :])
    for j, r in enumerate(rates):
        lower = np.diag(np.sqrt(np.arange(1, 1 + int(max(st[:, j])))), 1)
        jump = _restricted_one(st, m["index"], j, lower)
        ops.append(np.sqrt(r) * jump)
    for j, r in zip([0, -1], phi):
        n = st[:, j].astype(float)
        baseline -= r * (n[:, None] - n[None, :]) ** 2

    def decay(p):
        y = baseline * p
        for L in ops:
            y += (L @ (L @ p).T).T
        return y

    def condition(S):
        # Only a preconditioner. No coherences are eliminated.
        R = np.zeros_like(S)
        gamma = np.zeros_like(S)
        for L in ops:
            z = S.T @ (L @ S)
            R += z * z
            gamma += np.outer(z.diagonal(), z.diagonal())
        for j, r in zip([0, -1], phi):
            z = S.T @ (S * (st[:, j] * np.sqrt(2 * r))[:, None])
            R += z * z
            gamma += np.outer(z.diagonal(), z.diagonal())
        w = R.sum(axis=0)
        gamma = 0.5 * (w[:, None] + w[None, :]) - gamma
        np.fill_diagonal(R, R.diagonal() - w)
        R[0, :] = 1
        return lu_factor(R), gamma

    return decay, condition


def validate_periodic(m, fd, n):
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("even intervals required")
    if m["phase_rad"] != 0:
        raise ValueError("steady solver uses phase 0")
    if not np.isfinite(fd) or fd <= 0:
        raise ValueError("positive finite frequency required")


def coherent(m, fd, n, rtol):
    validate_periodic(m, fd, n)
    num = m["states"].sum(axis=1)
    # Rotating frame exp(i theta N), theta=2 pi fd t. All +/-2 harmonics retained.
    h = m["H_ghz"].tocoo()
    a = m["drive_cos_ghz"].tocoo()
    dh = num[h.row] - num[h.col]
    da = num[a.row] - num[a.col]
    if not np.isin(dh, [-2, 0, 2]).all() or not np.all(abs(da) == 1):
        raise ValueError("Unsupported excitation changes in the Hamiltonian")

    def matrix(q, mask, scale):
        return csr_matrix((q.data[mask] * scale / fd, (q.row[mask], q.col[mask])), shape=h.shape)

    const = matrix(h, dh == 0, 1) + matrix(a, abs(da) == 1, 0.5)
    const = const - diags(num.astype(float))
    pos = matrix(h, dh == 2, 1) + matrix(a, da == 1, 0.5)
    plus = pos + pos.T
    minus = pos - pos.T
    size = len(num)

    def rhs(theta, y):
        ham = const + np.cos(2 * theta) * plus + 1j * np.sin(2 * theta) * minus
        return (-1j * (ham @ y.reshape(size, size))).ravel()

    t = np.linspace(0, np.pi / 2, n // 2 + 1)
    sol = solve_ivp(
        rhs,
        (0, np.pi / 2),
        np.eye(size, dtype=complex).ravel(),
        method="DOP853",
        rtol=rtol,
        atol=rtol * 0.002,
        t_eval=t,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    U = [y.reshape(size, size) for y in sol.y.T]
    F = U[-1].T @ U[-1]
    # F is symmetric unitary at this phase. A real orthogonal basis diagonalizes it.
    for a in (0.31415926535, -0.777, 1.24):
        _, S = eigh(F.imag + a * F.real, driver="evd")
        diag = np.einsum("ij,ij->j", S, F @ S)
        err = float(np.max(abs(F @ S - S * diag)))
        if err < 2e-10:
            break
    if err >= 2e-9:
        raise ArithmeticError(f"coherent eigenbasis defect {err}")
    lam = np.exp(1j * np.angle(diag))
    U.extend([v.conj() @ F for v in U[-2:0:-1]])
    return S, lam, U, err, float(max(abs(abs(diag) - 1)))


@lru_cache
def quad(n):
    # Integrate the local quadratic through each triple of samples.
    q = np.zeros((n + 1, n + 1))
    for i in range(0, n, 2):
        q[i + 1] = q[i]
        q[i + 1, i : i + 3] += np.array([5, 8, -1]) / (12 * n)
        q[i + 2] = q[i]
        q[i + 2, i : i + 3] += np.array([1, 4, 1]) / (3 * n)
    return q


def solve(m, fd, loss=Loss(), n=4, tol=1e-9, rtol=3e-12, maxiter=180, full=False, diagnose=False):
    S, l, U, err, moderr = coherent(m, fd, n, rtol)
    decay, condition = baths(m, loss)
    factor, gamma = condition(S)
    h = 0.0005 / fd
    K = np.expm1(1j * (np.angle(l)[None, :] - np.angle(l)[:, None])) / h
    ii = np.diag_indices(len(S))
    denom = K + gamma
    denom[ii] = 1.0
    p = lu_solve(factor, np.eye(len(S))[0])
    x = np.diag(p.astype(complex))
    quadmat = quad(n)
    B = [u @ S for u in U]
    B[0] = S.astype(complex)
    Bdag = [b.conj().T.copy() for b in B]
    states = np.repeat(x[None, :, :], n, axis=0)
    for it in range(1, maxiter + 1):
        deriv = []
        labs = []
        for i in range(n):
            y = B[i] @ states[i] @ Bdag[i]
            labs.append(y)
            deriv.append(Bdag[i] @ decay(y) @ B[i])
        deriv.append(l.conj()[:, None] * deriv[0] * l[None, :])
        integral = (quadmat @ np.array(deriv).reshape(n + 1, -1)).reshape((n + 1, *x.shape))
        res = integral[-1] - K * x
        residual = float(np.linalg.norm(res))
        inner = float(np.linalg.norm(x + h * integral[:-1] - states) / h)
        if max(residual, inner) < tol:
            break
        diag = res.diagonal().real.copy()
        diag[0] = x.trace().real - 1
        delta = res / denom
        delta[ii] = -lu_solve(factor, diag)
        x = x + 0.5 * (delta + delta.conj().T)
        states = x + h * integral[:-1]
    else:
        raise ArithmeticError(f"stationary defect {residual} {inner}")
    theta = np.arange(n) * np.pi / n
    diag = np.array([a.diagonal().real for a in labs])
    V = m["target_voltage_v"].tocoo()
    mask = m["states"][V.row, -1] < m["states"][V.col, -1]
    c = np.array([np.sum(y[V.col[mask], V.row[mask]] * V.data[mask]) for y in labs])
    volts = 2 * (c * np.exp(-1j * theta)).real * 1e6
    V1 = 2 * np.mean(volts * np.exp(-1j * theta))
    probs = diag @ m["diagops"]["target_Pexc"]
    out = dict(
        hz=int(round(fd * 1e9)),
        dim=len(S),
        n=n,
        mean=float(probs.mean()),
        mean_p1=float((diag @ m["diagops"]["target_P1"]).mean()),
        leak=float((diag @ m["diagops"]["target_leak"]).mean()),
        amplitude_uv=float(abs(V1)),
        v_i_uv=float(V1.real),
        v_q_uv=float(-V1.imag),
        min_p=float(min(probs)),
        max_p=float(max(probs)),
        min_v_uv=float(-max(abs(volts))),
        max_v_uv=float(max(abs(volts))),
        n_iter=it,
        residual=residual,
        inner=inner,
        coherent_residual=err,
        modulus=moderr,
        trace_error=float(max(abs(diag.sum(1) - 1))),
    )
    if diagnose:
        out["min_eig"] = float(np.linalg.eigvalsh(labs[0])[0])
        out["mean_photons"] = float((diag @ m["diagops"]["total_bus_photons"]).mean())
    if full:
        return out, labs, volts, probs
    return out
