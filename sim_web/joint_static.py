"""Independent zero-drive spectral enclosures, energy/h in GHz.

The full finite Hamiltonian couples total-number blocks n and n+2.
We retain through n=4,5 explicitly and bound the entire remaining tail.
Spectral inequalities are analytic. Floating point is not interval arithmetic.
"""
from joint_scan import *
from joint_accept import require
from scipy import sparse
from scipy.sparse.linalg import eigsh, splu
import numpy as np
from itertools import combinations_with_replacement

base = D / "static"
dev = CONFIG.copy()
order = MODE_ORDER.copy()
hi_spec = [9, 10, 11, 9]


def pars(ids):
    f = np.array([dev["source_bare_ghz"], *[dev[f"f{i}_ghz"] for i in ids], dev["target_bare_ghz"]])
    G = np.array([[dev[f"gs{i}_mhz"] for i in ids], [(-1) ** i * dev[f"gt{i}_mhz"] for i in ids]]) * 0.001
    a = np.array([dev[x + "_alpha_mhz"] for x in ["source", "target"]]) * 0.001
    return f, G, a


def spaces(ids, par, spec):
    d, l, k, b = spec
    N = len(ids) + 2
    f, G, a = pars(ids)
    lim = 4 + par
    blocks = []
    for t in range(par, lim + 1, 2):
        choices = np.array(list(combinations_with_replacement(range(N), t)), dtype=int)
        states = np.zeros((len(choices), N), dtype=np.int8)
        for i in range(t):
            states[np.arange(len(choices)), choices[:, i]] += 1
        active = (
            (states[:, 0] < d)
            & (states[:, -1] < d)
            & (states[:, 1:-1].max(1) < l)
            & (states[:, 1:-1].sum(1) <= b)
        )
        blocks.append(states[active])
    st = np.concatenate(blocks)
    n = len(st)
    expect(
        dimension(len(ids), d, l, lim, b)
        == n + (dimension(len(ids), d, l, lim - 1, b) - sum(len(x) for x in blocks[:-1])),
        "layer dimension",
    )
    rows = []
    cols = []
    data = []
    key = np.random.default_rng(9381).integers(1, 2**62, size=N, dtype=np.int64)
    keys = st @ key
    idx = np.argsort(keys)
    sk = keys[idx]
    expect(np.all(sk[1:] != sk[:-1]), "basis key collision")
    for j in [0, -1]:
        for m in range(1, N - 1):
            for delta in (-1, 1):
                ix = np.flatnonzero(
                    (st[:, j] < d - 1)
                    & (st[:, m] + delta >= 0)
                    & (st[:, m] + delta < l)
                    & (st.sum(1) + 1 + delta <= lim)
                    & (st[:, 1:-1].sum(1) + delta <= b)
                )
                q = st[ix].copy()
                q[:, j] += 1
                q[:, m] += delta
                iy = idx[np.searchsorted(sk, q @ key)]
                expect(np.array_equal(st[iy], q), "basis lookup")
                rows.append(ix)
                cols.append(iy)
                data.append(G[j, m - 1] * np.sqrt(q[:, j].astype(float) * np.maximum(q[:, m], st[ix, m])))
    V = sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    y = st[:, [0, -1]].astype(float)
    H = V + V.T + sparse.diags(st @ f + 0.5 * (y * (y - 1)) @ a)
    return st, H.tocsr(), list(map(len, blocks))


def bounds(ids, spec):
    """Lower bound on the compression of H to each parity tail n,n+2,..."""
    d, l, k, b = spec
    f, G, a = pars(ids)
    h = np.diag(f)
    h[[0, -1], 1:-1] = G
    h[1:-1, [0, -1]] = G.T
    off = {n: float((n + 2) * 0.5 * sum(np.linalg.norm(g) for g in G)) for n in range(k + 1)}
    lb = {}
    diag = {}
    for n in range(k, 0, -1):
        t = h.copy()
        t[[0, -1], [0, -1]] += 0.5 * min(n - 1, d - 2) * np.minimum(a, 0)
        e = n * float(np.linalg.eigvalsh(t)[0])
        diag[n] = e
        lb[n] = e if n + 2 > k else 0.5 * (e + lb[n + 2] - np.hypot(e - lb[n + 2], 2 * off[n]))
    return off, lb, diag


def one_parity(ids, spec, par, compare=False):
    off, lb, diag = bounds(ids, spec)
    st, H, (r, s, t) = spaces(ids, par, spec)
    if compare:
        d, l, k, b = spec
        other = model.build(
            dev, ids, levels=d, bus_levels=l, total_cutoff=4 + par, field_cap=b, max_dimension=10000
        )
        I = [other["index"][x.tobytes()] for x in st]
        delta = H - other["H_ghz"][I, :][:, I]
        expect(not delta.nnz or max(abs(delta.data)) < 3e-14, "projected matrix mismatch")
    A = H[:r, :r].toarray()
    T = H[r : r + s, :r].toarray()
    C = H[r : r + s, r : r + s].tocsc()
    ea, wa = np.linalg.eigh(A)
    lab = r - 1 if par else 0
    expect(not par or st[lab, -1] == 1, "target label")
    i = int(np.argmax(wa[lab] ** 2))
    ce = ea[i]
    # A safe upper bound on the candidate energy. Cut only for computing a norm bound.
    low = float(ce - 0.0038)
    high = float(ce + 0.0001)
    expect(high < lb[par + 2] and low < high, "invalid bracket")
    cutoff = 4 + par
    penalty = off[cutoff] ** 2 / (lb[cutoff + 2] - high)
    expect(diag[cutoff] - penalty > high, "invalid tail correction")
    # Certify the same eigenvalue index in full, upper and lower compressions.
    # Lower comparison loses penalty ONLY on the top retained shell.
    margins = []
    for E, nneg in [(low, i), (high, i + 1)]:
        for corr in [0.0, off[2 + par] ** 2 / (diag[cutoff] - penalty - E)]:
            expect(diag[par + 2] - E - corr > 0, "singular Schur complement")
            z = splu(C - sparse.eye(s, format="csc") * (E + corr)).solve(T)
            small = A - np.eye(r) * E - T.T @ z
            ww = np.linalg.eigvalsh(small)
            margins.append(float(min(abs(ww))))
            expect(margins[-1] > 1.0e-8 and int((ww < 0.0).sum()) == nneg, "ambiguous inertia")

    def ritz(mu):
        Ht = H - sparse.diags(np.r_[np.zeros(r + s), np.full(t, mu)])
        if len(st) <= 480:
            ee, vv = np.linalg.eigh(Ht.toarray())
        else:
            ee, vv = eigsh(
                Ht,
                k=min(len(st) - 1, i + 3),
                which="SA",
                tol=1.0e-13,
                v0=np.random.default_rng(553).normal(size=len(st)),
                ncv=min(len(st), max(32, 2 * (i + 3) + 8)),
            )
        expect(
            low < ee[i] < high and np.count_nonzero((low < ee) & (ee < high)) == 1,
            "eigenvalue outside bracket",
        )
        x = vv[:, i]
        e = float(ee[i])
        res = float(np.linalg.norm(Ht @ x - e * x))
        expect(res < 1.0e-10 and low < e - res <= e + res < high, "large eigenvalue defect")
        return dict(val=e, defect=res, overlap=float(x[lab] ** 2), weight_top=float(x[-t:] @ x[-t:]))

    lower = ritz(penalty)
    upper = ritz(0.0)
    # pad by an additional 1 mHz per edge; not an interval arithmetic claim
    lval = lower["val"] - lower["defect"] - 1.0e-12
    uval = upper["val"] + upper["defect"] + 1.0e-12
    expect(lval <= uval, "reversed interval")
    return dict(
        low=lval,
        high=uval,
        lower=lower,
        upper=upper,
        index=i,
        bracket=[low, high],
        block_dims=[r, s, t],
        margin=min(margins),
        tail_lb=lb[cutoff + 2],
        penalty=penalty,
        first_tail_lb=lb[par + 2],
        off=off[cutoff],
        leading=float(ce),
    )


def static(m, spec=hi_spec):
    expect(1 <= m <= len(order), "unsupported mode count")
    expect(spec[2] >= 7, "tail bound requires K >= 7")
    ids = sorted(order[:m])
    g, p = [one_parity(ids, spec, par, compare=m <= 3) for par in [0, 1]]
    lo = (p["low"] - g["high"]) * 1.0e9
    hi = (p["high"] - g["low"]) * 1.0e9
    expect(hi >= lo and hi - lo < 1000, "static interval too wide")
    return dict(
        m=m,
        ids=ids,
        spec=spec,
        full_dimension=dimension(m, *spec),
        ground=g,
        target=p,
        min_hz=lo,
        max_hz=hi,
        mid_hz=(lo + hi) / 2,
        width_hz=hi - lo,
    )


def frozen_static(m, spec, path):
    sig = store.digest(
        dict(ids=sorted(order[:m]), spec=spec, device=dev, source=store.implementation("joint_static.py"))
    )
    if path.exists():
        return store.unwrap(read(path), sig)
    value = static(m, spec)
    dump(path, store.wrap(value, sig))
    return value


def go(end):
    expect(1 <= end <= len(order), "unsupported mode count")
    assert_frozen(D / "protocol.json", physics())
    for m in range(1, end + 1):
        r = frozen_static(m, hi_spec, base / f"M{m}.json")
        expect(r["ids"] == sorted(order[:m]), "wrong mode IDs")
        print("static", m, r["mid_hz"], r["width_hz"], flush=True)


if __name__ == "__main__":
    go(int(sys.argv[1]))
