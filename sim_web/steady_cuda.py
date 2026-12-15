"""Independent CUDA double precision implementation of the periodic equations."""
from convergence import ROOT, system, Loss, check, CASES, solve
import os, sys, math, time

sys.path.insert(0, str(ROOT / "runs" / "steady_gpu_lib"))
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / "runs" / "steady_cuda_cache"))
import cupy as cp
from cupyx.scipy.sparse import csr_matrix
from cupyx.scipy.linalg import lu_factor, lu_solve
import numpy as np
from scipy import sparse
from scipy.integrate._ivp import dop853_coefficients as rk
from steady import quad, validate_periodic
from basis import _restricted_one
from functools import lru_cache


def op(A):
    B = A.astype(complex).tocsr()
    B.eliminate_zeros()
    return csr_matrix(B)


def norm(x):
    return float(cp.linalg.norm(x))


def propagate(m, f, n, rtol):
    validate_periodic(m, f, n)
    st = m["states"]
    total = st.sum(axis=1)
    H = m["H_ghz"].tocoo()
    D = m["drive_cos_ghz"].tocoo()

    def split(A, mask, scale=1):
        return sparse.csr_matrix((A.data[mask] * scale / f, (A.row[mask], A.col[mask])), shape=A.shape)

    diff = total[H.row] - total[H.col]
    dd = total[D.row] - total[D.col]
    P = split(H, diff == 2) + split(D, dd == 1, 0.5)
    C = split(H, diff == 0) + D.tocsr() * (0.5 / f) - sparse.diags(total)
    full = (C + P + P.T).tocsr()
    full.sum_duplicates()
    full.sort_indices()
    full.eliminate_zeros()
    row = full.tocoo()
    index = cp.asarray(total[row.row] - total[row.col])
    mat = op(full)
    data = -1j * mat.data.copy()
    if not np.array_equal(mat.indices.get(), full.indices):
        raise ArithmeticError("sparse matrix indices changed on transfer")
    drive = cp.abs(index) == 1
    static = cp.where(drive, data * 0.5, 0j)
    oscillating = data - static
    harmonic = cp.where(drive, 2 * index, index)

    def rhs(t, u):
        mat.data[:] = static + oscillating * cp.exp((1j * t) * harmonic)
        return mat @ u

    d = len(st)
    eye = cp.eye(d, dtype=cp.complex128)
    u = [eye]
    # Same explicit DOP853 step with a componentwise mixed error norm.
    ks = cp.empty((13, d * d), dtype=cp.complex128)
    A = cp.array(rk.A[:12, :12], dtype=cp.complex128)
    B = cp.array(rk.B, dtype=cp.complex128)
    E = cp.array([rk.E5, rk.E3], dtype=cp.complex128)
    t = 0.0
    h = 0.08
    y = eye.ravel()
    ks[0] = rhs(0, eye).ravel()
    count = 0
    for target in np.linspace(0, np.pi / 2, n // 2 + 1)[1:]:
        while t < target - 2e-15:
            step = min(target - t, h)
            count += 1
            if count > 500:
                raise ArithmeticError("DOP853 step limit")
            for i in range(1, 12):
                z = y + step * (A[i, :i] @ ks[:i])
                ks[i] = rhs(t + step * rk.C[i], z.reshape(d, d)).ravel()
            z = y + step * (B @ ks[:12])
            ks[12] = rhs(t + step, z.reshape(d, d)).ravel()
            e = (E @ ks) / (rtol * (0.002 + cp.maximum(cp.abs(y), cp.abs(z))))
            e5, e3 = cp.sum(cp.abs(e) ** 2, axis=1).get()
            error = abs(step) * e5 / (max(e5 + 0.01 * e3, 1e-200) ** 0.5 * d)
            if not math.isfinite(error):
                raise ArithmeticError("DOP853 error")
            h = step * min(2.0, max(0.2, 0.90 * max(error, 1e-60) ** (-0.125)))
            if error < 1:
                t += step
                y = z
                ks[0] = ks[12]
        u.append(y.reshape(d, d))
    del ks
    F = u[-1].T @ u[-1]
    for a in (0.31415926535, -0.777, 1.24):
        _, S = cp.linalg.eigh(F.imag + a * F.real)
        FS = F @ S
        diag = cp.sum(S * FS, axis=0)
        err = float(cp.max(cp.abs(FS - S * diag)))
        if err < 2.0e-10:
            break
    if err >= 2e-9:
        raise ArithmeticError(f"defect {err}")
    phase = cp.angle(diag)
    u.extend([v.conj() @ F for v in u[-2:0:-1]])
    return S, phase, u, err, float(cp.max(cp.abs(cp.abs(diag) - 1.0)))


def dissipate(m, S):
    loss = Loss()
    freq = m["metadata"]["frequencies_ghz"]
    rates = np.array(
        [1 / loss.source_t1, *[x / (4.586 * loss.mode15_t1) for x in freq], 1 / loss.target_t1]
    )
    st = m["states"]
    w = cp.asarray(st @ rates)
    base = -0.5 * (w[:, None] + w[None, :])
    R = cp.zeros_like(S)
    gamma = cp.zeros_like(S)
    jumps = []
    for j, rate in enumerate(rates):
        lower = np.diag(np.sqrt(np.arange(1, 1 + int(st[:, j].max())) * rate), 1)
        L = _restricted_one(st, m["index"], j, lower).tocoo()
        rows = cp.asarray(L.row)
        cols = cp.asarray(L.col)
        weights = cp.asarray(L.data)
        jumps.append((rows, cols, weights))
        z = S[rows].T @ (weights[:, None] * S[cols])
        R += z * z
        gamma += cp.outer(z.diagonal(), z.diagonal())
    for j, t2 in [(0, loss.source_t2), (-1, loss.target_t2)]:
        n = cp.asarray(st[:, j], dtype=cp.float64)
        r = 1 / t2 - 0.5 * rates[j]
        base -= r * (n[:, None] - n[None, :]) ** 2
        z = S.T @ (S * (n * math.sqrt(2 * r))[:, None])
        R += z * z
        gamma += cp.outer(z.diagonal(), z.diagonal())
    w = R.sum(axis=0)
    gamma = 0.5 * (w[:, None] + w[None, :]) - gamma
    ii = cp.diag_indices(len(st))
    R[ii] -= w
    R[0, :] = 1.0

    def decay(x):
        y = base * x
        for r, c, v in jumps:
            y[r[:, None], r[None, :]] += v[:, None] * v[None, :] * x[c[:, None], c[None, :]]
        return y

    return decay, lu_factor(R), gamma


def gpu_solve(m, hz, n, rtol=2.0e-12, maxiter=250):
    fd = hz * 1e-9
    S, phase, u, err, mod = propagate(m, fd, n, rtol)
    d = len(S)
    decay, factor, gamma = dissipate(m, S)
    step = 0.0005 / fd
    K = (cp.exp(1j * (phase[None, :] - phase[:, None])) - 1.0) / step
    # Avoid subtractive cancellation in the real part.
    K.real = -2 * cp.sin(0.5 * (phase[None, :] - phase[:, None])) ** 2 / step
    ii = cp.diag_indices(d)
    denom = K + gamma
    denom[ii] = 1.0
    x = cp.diag(lu_solve(factor, cp.eye(d)[0])).astype(cp.complex128)
    B = [v @ S for v in u]
    B[0] = S.astype(cp.complex128)
    del u
    adj = [v.conj().T for v in B]
    states = cp.repeat(x[None, :, :], n, axis=0)
    deriv = cp.empty((n + 1, d, d), dtype=cp.complex128)
    q = cp.array(quad(n), dtype=cp.complex128)
    l = cp.exp(1j * phase)
    for it in range(1, maxiter + 1):
        for i in range(n):
            rho = B[i] @ states[i] @ adj[i]
            deriv[i] = adj[i] @ decay(rho) @ B[i]
        deriv[-1] = l.conj()[:, None] * deriv[0] * l[None, :]
        integral = (q @ deriv.reshape(n + 1, -1)).reshape(n + 1, d, d)
        res = integral[-1] - K * x
        residual = norm(res)
        inner = norm(x + step * integral[:-1] - states) / step
        if max(inner, residual) < 1e-9:
            break
        diag = res.diagonal().real.copy()
        diag[0] = x.trace().real - 1
        dx = res / denom
        dx[ii] = -lu_solve(factor, diag)
        x = x + 0.5 * (dx + dx.conj().T)
        states = x + step * integral[:-1]
    else:
        raise ArithmeticError("periodic iteration")
    del integral, deriv
    V = m["target_voltage_v"].tocoo()
    mask = m["states"][V.row, -1] < m["states"][V.col, -1]
    r, c, v = cp.asarray(V.row[mask]), cp.asarray(V.col[mask]), cp.asarray(V.data[mask])
    cs = []
    diag = []
    for i in range(n):
        rho = B[i] @ states[i] @ adj[i]
        if i == 0:
            mineig = float(cp.linalg.eigvalsh(rho)[0])
        cs.append(complex(cp.sum(v * rho[c, r])))
        diag.append(rho.diagonal().real.get())
    diag = np.array(diag)
    theta = np.arange(n) * np.pi / n
    volts = 2 * (np.array(cs) * np.exp(-1j * theta)).real * 1e6
    V1 = 2 * np.mean(volts * np.exp(-1j * theta))
    probs = diag @ m["diagops"]["target_Pexc"]
    return dict(
        hz=hz,
        dim=d,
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
        modulus=mod,
        trace_error=float(max(abs(diag.sum(1) - 1))),
        min_eig=mineig,
        mean_photons=float((diag @ m["diagops"]["total_bus_photons"]).mean()),
    )


def compare(tag, h, n, ref=None):
    m = system(tag)
    start = time.perf_counter()
    row = gpu_solve(m, h, n)
    check(row, h, n, CASES[tag])
    secs = time.perf_counter() - start
    print("device", tag, h, n, secs, row["n_iter"], row["mean"], row["amplitude_uv"], flush=True)
    if ref is not None:
        diff = {
            k: abs(row[k] - ref[k])
            for k in ("mean", "mean_p1", "leak", "amplitude_uv", "v_i_uv", "v_q_uv", "mean_photons")
        }
        print("errors", diff, flush=True)
        if max(diff.values()) > 1e-7:
            raise ArithmeticError(diff)
        return dict(tag=tag, hz=h, n=n, diff=diff, seconds=secs)
    return row
