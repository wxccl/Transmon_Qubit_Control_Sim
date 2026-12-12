"""Truncated Duffing and photon basis, with full counter-rotating couplings."""
import numpy as np
from scipy.sparse import coo_matrix


def dimension(modes, levels=4, bus_levels=4, total_cutoff=4, field_total_cap=None):
    """Count states by generating functions; does not enumerate the basis."""
    cap = total_cutoff if field_total_cap is None else min(field_total_cap, total_cutoff)
    field = np.zeros(total_cutoff + 1, dtype=object)
    field[0] = 1
    for _ in range(modes):
        nxt = np.zeros_like(field)
        for n in range(cap + 1):
            for q in range(min(bus_levels - 1, n) + 1):
                nxt[n] += field[n - q]
        field = nxt
    return sum(
        int(field[k])
        for s in range(levels)
        for t in range(levels)
        for k in range(min(cap, total_cutoff - s - t) + 1)
    )


def make_basis(modes, levels=4, bus_levels=4, total_cutoff=4, field_total_cap=None):
    cap = total_cutoff if field_total_cap is None else min(field_total_cap, total_cutoff)
    dims = [levels] + [bus_levels] * modes + [levels]
    states = []

    def rec(prefix, remaining, photons):
        site = len(prefix)
        if site == len(dims):
            states.append(prefix)
            return
        limit = min(dims[site] - 1, remaining)
        if 0 < site < len(dims) - 1:
            limit = min(limit, cap - photons)
        for n in range(limit + 1):
            rec(prefix + [n], remaining - n, photons + (n if 0 < site < len(dims) - 1 else 0))

    rec([], total_cutoff, 0)
    values = np.asarray(states, dtype=np.int8)
    assert len(values) == dimension(modes, levels, bus_levels, total_cutoff, cap)
    return values, {row.tobytes(): i for i, row in enumerate(values)}


def _restricted_one(states, index, site, operator):
    rr, cc, vv = [], [], []
    entries = [np.flatnonzero(abs(operator[:, n]) > 1e-14) for n in range(operator.shape[1])]
    for col, original in enumerate(states):
        state = original.copy()
        for row_value in entries[original[site]]:
            state[site] = row_value
            row = index.get(state.tobytes())
            if row is not None:
                rr.append(row)
                cc.append(col)
                vv.append(operator[row_value, original[site]])
        state[site] = original[site]
    return coo_matrix((vv, (rr, cc)), shape=(len(states), len(states))).tocsr()
