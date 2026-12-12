"""Truncated charge and photon basis, with full counter-rotating couplings."""
import time
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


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


def _weighted_fields(states, index, weights, bus_levels, total_cutoff, field_cap):
    """All weighted field ports in one basis pass, never M repeated scans."""
    weights = np.asarray(weights)
    m = weights.shape[1]
    n = len(states)
    photons = states[:, 1:-1].sum(1)
    total = states.sum(1)
    occupied_count = np.count_nonzero(states[:, 1:-1], axis=1)
    create = (photons < field_cap) & (total < total_cutoff)
    full_count = np.count_nonzero(states[:, 1:-1] == bus_levels - 1, axis=1)
    links = int(occupied_count.sum() + np.sum((m - full_count)[create]))
    rr = np.empty(links, np.int32)
    cc = np.empty(links, np.int32)
    values = np.empty((len(weights), links), complex)
    cursor = 0
    for col, original in enumerate(states):
        state = original.copy()
        for j in np.flatnonzero(original[1:-1]):
            nj = int(original[j + 1])
            state[j + 1] = nj - 1
            row = index.get(state.tobytes())
            assert row is not None
            rr[cursor] = row
            cc[cursor] = col
            values[:, cursor] = weights[:, j] * (-1j * np.sqrt(nj))
            cursor += 1
            state[j + 1] = nj
        if create[col]:
            for j in range(m):
                nj = int(original[j + 1])
                if nj >= bus_levels - 1:
                    continue
                state[j + 1] = nj + 1
                row = index.get(state.tobytes())
                assert row is not None
                rr[cursor] = row
                cc[cursor] = col
                values[:, cursor] = weights[:, j] * (1j * np.sqrt(nj + 1))
                cursor += 1
                state[j + 1] = nj
    assert cursor == links
    return [coo_matrix((row, (rr, cc)), shape=(n, n)).tocsr() for row in values]


def build(par, levels=4, bus_levels=4, total_cutoff=4, field_total_cap=None, max_dimension=400):
    started = time.perf_counter()

    ids = list(par["mode_indices"])
    modes = len(ids)
    count = dimension(modes, levels, bus_levels, total_cutoff, field_total_cap)
    if count > max_dimension:
        raise MemoryError(
            f"Requested dimension {count:,} exceeds explicit resource cap {max_dimension:,}; "
            "choose fewer modes or an explicit independently checked total field-photon cap."
        )
    states, index = make_basis(modes, levels, bus_levels, total_cutoff, field_total_cap)
    loc = par["local"]
    n = len(states)
    photons = states[:, 1:-1].sum(1)
    total = states.sum(1)
    en = np.real(loc[0]["energies_ghz"][states[:, 0]] + loc[1]["energies_ghz"][states[:, -1]])
    en = en + states[:, 1:-1] @ np.asarray(par["frequencies_ghz"])
    rr, cc, vv = list(range(n)), list(range(n)), list(en)
    cap = total_cutoff if field_total_cap is None else field_total_cap
    for qsite, entry, coupling in (
        (0, loc[0], par["source_g_mhz"]),
        (modes + 1, loc[1], par["target_g_mhz"]),
    ):
        q = np.asarray(entry["charge_normalized"])[:levels, :levels]
        nonzeros = [np.flatnonzero(abs(q[:, j]) > 1e-14) for j in range(levels)]
        for col, original in enumerate(states):
            state = original.copy()
            current = int(original[qsite])
            occupied = np.flatnonzero(original[1:-1])
            for dest in nonzeros[current]:
                delta = int(dest) - current
                state[qsite] = dest
                for sign in (-1, 1):
                    if total[col] + delta + sign > total_cutoff:
                        continue
                    if sign == 1 and photons[col] >= cap:
                        continue
                    candidates = occupied if sign == -1 else range(modes)
                    for j in candidates:
                        field_n = int(original[j + 1])
                        new_n = field_n + sign
                        if new_n < 0 or new_n >= bus_levels:
                            continue
                        state[j + 1] = new_n
                        row = index.get(state.tobytes())
                        if row is not None:
                            field_matrix = (
                                1j * np.sqrt(field_n + 1) if sign == 1 else -1j * np.sqrt(field_n)
                            )
                            rr.append(row)
                            cc.append(col)
                            vv.append(coupling[j] * 0.001 * q[dest, current] * field_matrix)
                        state[j + 1] = field_n
            state[qsite] = current
    h = coo_matrix((vv, (rr, cc)), shape=(n, n), dtype=complex).tocsr()
    h.sum_duplicates()
    del rr, cc, vv
    for site, entry in ((0, loc[0]), (modes + 1, loc[1])):
        if "local_hamiltonian_ghz" in entry:
            local_h = np.asarray(entry["local_hamiltonian_ghz"])[:levels, :levels]
            h = h + _restricted_one(states, index, site, local_h - np.diag(local_h.diagonal()))
    drive = _restricted_one(states, index, 0, loc[0]["charge_normalized"])
    voltage = _restricted_one(
        states, index, modes + 1, np.asarray(par["target_charge_voltage_operator"])
    )
    drive = par["source_local_drive_cosine_ghz"] * drive
    field_drive, field_voltage = _weighted_fields(
        states,
        index,
        [par["field_drive_cosine_ghz"], par["target_voltage_field_v"]],
        bus_levels,
        total_cutoff,
        cap,
    )
    drive += field_drive
    voltage += field_voltage
    for name, op in (("Hamiltonian", h), ("drive", drive), ("voltage", voltage)):
        defect = op - op.getH()
        if np.max(abs(defect.data), initial=0) > 1e-11:
            raise ValueError(name + " is not Hermitian")
    diagops = {
        "target_Pexc": (states[:, -1] != 0).astype(float),
        "target_P0": (states[:, -1] == 0).astype(float),
        "target_P1": (states[:, -1] == 1).astype(float),
        "source_Pexc": (states[:, 0] != 0).astype(float),
        "total_bus_photons": photons.astype(float),
        "top_total": (total == total_cutoff).astype(float),
        "top_local": ((states[:, 0] == levels - 1) | (states[:, -1] == levels - 1)).astype(float),
        "top_bus": np.any(states[:, 1:-1] == bus_levels - 1, axis=1).astype(float),
    }
    if field_total_cap is not None:
        diagops["field_total_cap_boundary"] = (photons == field_total_cap).astype(float)
    metadata = {
        "mode_indices": ids,
        "levels": levels,
        "bus_levels": bus_levels,
        "total_cutoff": total_cutoff,
        "field_total_photon_cap": field_total_cap,
        "dimension": n,
        "hamiltonian_nnz": int(h.nnz),
        "basis_bytes": states.nbytes,
        "static_csr_bytes": h.data.nbytes + h.indices.nbytes + h.indptr.nbytes,
        "frequencies_ghz": np.asarray(par["frequencies_ghz"]).tolist(),
        "source_g_mhz": np.asarray(par["source_g_mhz"]).tolist(),
        "target_g_mhz": np.asarray(par["target_g_mhz"]).tolist(),
        "rotating_wave_approximation": False,
        "dense_period_propagator": False,
    }
    metadata.update(build_seconds=time.perf_counter() - started, dense_period_propagator=True)
    return dict(
        H_ghz=h,
        drive_cos_ghz=drive,
        target_voltage_v=voltage,
        diagops=diagops,
        states=states,
        index=index,
        dimension=n,
        metadata=metadata,
    )
