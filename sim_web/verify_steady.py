"""Laboratory-frame checks, with independent construction of the Lindblad operators."""
from check_steady import *
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix, diags
from threadpoolctl import threadpool_limits


def direct(m, hz, loss, n=8, dense=False):
    fd = hz / 1.0e9
    row, states, v, p = solve(m, fd, loss, n=n, full=True, diagnose=True)
    bus_lifetimes = [
        loss.mode15_t1 * (4.586 / f if loss.equal_q else 1.0) / (1.0 if k == 15 else loss.other_rate_scale)
        for k, f in zip(m["metadata"]["mode_indices"], m["metadata"]["frequencies_ghz"])
    ]
    t1 = [loss.source_t1, *bus_lifetimes, loss.target_t1]
    st = m["states"]
    dim = len(st)
    jumps = []
    for k, tau in enumerate(t1):
        cols = np.flatnonzero(st[:, k])
        dst = st[cols].copy()
        dst[:, k] -= 1
        rows = [m["index"][x.tobytes()] for x in dst]
        jumps.append(
            coo_matrix((np.sqrt(st[cols, k] / (1000 * tau)), (rows, cols)), shape=(dim, dim)).tocsr()
        )
    for k, tau in ((0, loss.source_t2), (-1, loss.target_t2)):
        jumps.append(diags(np.sqrt((2 / tau - 1 / t1[k]) / 1000) * st[:, k]))
    # A separate full laboratory-frame integration, no parity, no rotating coordinates.
    H = -2j * np.pi * m["H_ghz"] - 0.5 * sum((j.T @ j for j in jumps))
    A = -2j * np.pi * m["drive_cos_ghz"]

    def rhs(t, y):
        rho = y.reshape(dim, dim)
        a = H + np.cos(2 * np.pi * fd * t) * A
        change = a @ rho + (a.conj() @ rho.T).T
        for j in jumps:
            change += j @ (j @ rho.T).T
        return change.ravel()

    count = 512 if dense else 2 * n
    t = np.arange(count + 1) / (count * fd)
    ref = solve_ivp(
        rhs,
        (0, t[-1]),
        states[0].ravel(),
        t_eval=t,
        method="DOP853",
        max_step=t[-1] / 96,
        rtol=2e-11,
        atol=1e-16,
    )
    if not ref.success:
        raise RuntimeError(ref.message)
    r = ref.y.T.reshape(-1, dim, dim)
    norm = np.linalg.norm
    if dense:
        den = r.diagonal(axis1=1, axis2=2).real
        vc = np.einsum("ij,kji->k", m["target_voltage_v"].toarray(), r).real * 1e6
        pc = den @ m["diagops"]["target_Pexc"]
        row.update(
            sample_p_min=float(pc.min()),
            sample_p_max=float(pc.max()),
            sample_v_min_uv=float(vc.min()),
            sample_v_max_uv=float(vc.max()),
            cycle_v1_uv=float(abs(2 * np.mean(vc[:-1] * np.exp(-2j * np.pi * fd * t[:-1])))),
            cycle_p=float(pc[:-1].mean()),
            sample_count=count,
        )
    y = r[: -1 : count // (2 * n)]
    pt = np.trace(
        y[:, m["diagops"]["target_Pexc"]][:, :, m["diagops"]["target_Pexc"]], axis1=1, axis2=2
    ).real
    vt = np.einsum("ij,kji->k", m["target_voltage_v"].toarray(), y).real * 1.0e6
    row.update(
        return_error=float(norm(r[-1] - r[0])),
        return_error_per_us=float(norm(r[-1] - r[0]) * fd * 1000),
        hermiticity_error=float(norm(r[0] - r[0].conj().T)),
        direct_dp=float(max(abs(pt - np.r_[p, p]))),
        direct_dv_uv=float(max(abs(vt - np.r_[v, -v]))),
    )
    return row


def main():
    data = json.loads((OUT / "base" / "scan.json").read_text())
    cases = {}
    for kind in ("p", "v", "dip", "table"):
        best = data[kind] if kind != "table" else {"hz": 4698000000}
        hz = best["hz"]
        cases[kind] = []
        for n in (4, 8, 16):
            r = direct(get("base"), hz, Loss(), n, dense=(n == 16))
            cases[kind].append(r)
            print(
                kind,
                n,
                hz,
                r["mean"],
                r["amplitude_uv"],
                r["return_error"],
                r["direct_dp"],
                r["direct_dv_uv"],
                flush=True,
            )
    (OUT / "lab_verification.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
