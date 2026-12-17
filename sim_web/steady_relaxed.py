"""Under-relax the stationary iteration. Preserve the frozen CUDA operator and raw stopping tests."""


def relaxed_solve(m, hz, n, scale=0.5, rtol=2.0e-12, maxiter=250):
    from steady_cuda import propagate, dissipate, cp, lu_solve, quad, norm, np
    if not 0 < scale <= 1:
        raise ValueError("invalid relaxation")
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
        x = x + scale * 0.5 * (dx + dx.conj().T)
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
