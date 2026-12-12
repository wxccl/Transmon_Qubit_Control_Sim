"""Duffing / multimode model with X-X couplings and a single local cosine drive."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from basis import dimension, make_basis, _restricted_one
from settings import MAX_DIM


def build(cfg, ids, *, levels=4, bus_levels=4, total_cutoff=4, field_cap=2, max_dimension=MAX_DIM):
    """Form P H P by applying the two ladder operators before projection."""
    ids = list(ids)
    shape = (len(ids), levels, bus_levels, total_cutoff, field_cap)
    if dimension(*shape) > max_dimension:
        raise ValueError("超过联合维数限制")
    states, index = make_basis(*shape)
    size = len(states)
    ns, nt = states[:, 0], states[:, -1]
    line = states[:, 1:-1]
    freqs = np.array([cfg[f"f{m}_ghz"] for m in ids], dtype=float)
    gs = [cfg[f"gs{m}_mhz"] for m in ids]
    gt = [(-1) ** m * cfg[f"gt{m}_mhz"] for m in ids]
    energy = line @ freqs
    for tag, n in (("source", ns), ("target", nt)):
        energy += cfg[tag + "_bare_ghz"] * n + 0.0005 * cfg[tag + "_alpha_mhz"] * n * (n - 1)
    rows = list(range(size))
    cols = rows.copy()
    values = energy.tolist()
    # Enumerate only qubit-raising edges. Insert their conjugates simultaneously.
    for col, old in enumerate(states):
        for end, couplings in ((0, gs), (-1, gt)):
            if old[end] + 1 >= levels:
                continue
            for j, g in enumerate(couplings, 1):
                for step in (-1, 1):
                    if old[j] + step < 0:
                        continue
                    new = old.copy()
                    new[end] += 1
                    new[j] += step
                    row = index.get(new.tobytes())
                    if row is None:
                        continue
                    value = 0.001 * g * np.sqrt((1 + int(old[end])) * int(max(old[j], new[j])))
                    rows.extend([row, col])
                    cols.extend([col, row])
                    values.extend([value, value])
    h = coo_matrix((values, (rows, cols)), shape=(size, size)).tocsr()
    h.eliminate_zeros()
    lower = np.diag(np.sqrt(np.arange(1, levels)), 1)
    x = lower + lower.T
    drive = 0.001 * cfg["drive_mhz"] * _restricted_one(states, index, 0, x)
    voltage = cfg["target_zpf_uv"] * 1e-6 * _restricted_one(states, index, -1, x)
    photons = line.sum(1)
    total = states.sum(1)
    diagops = dict(
        target_Pexc=nt > 0,
        target_P0=nt == 0,
        target_P1=nt == 1,
        target_leak=nt >= 2,
        source_Pexc=ns > 0,
        total_bus_photons=photons,
        top_total=total == total_cutoff,
        top_local=(ns == levels - 1) | (nt == levels - 1),
        top_bus=np.any(line == bus_levels - 1, axis=1),
        field_total_cap_boundary=photons == field_cap,
    )
    meta = dict(
        model="Duffing",
        mode_indices=ids,
        levels=levels,
        bus_levels=bus_levels,
        total_cutoff=total_cutoff,
        field_total_photon_cap=field_cap,
        dimension=size,
        frequencies_ghz=freqs.tolist(),
        source_g_mhz=gs,
        target_g_mhz=gt,
        coupling_and_drive_RWA=False,
        source_drive_mhz=cfg["drive_mhz"],
        phase_deg=cfg["phase_deg"],
        voltage_definition="local quadrature X_t times estimated target_zpf_uv",
        target_zpf_uv=cfg["target_zpf_uv"],
        default_mode_16_origin="S1 extrapolation",
        default_modes_17_18_origin="linear extension of S1 modes 12-15",
    )
    return dict(
        H_ghz=h,
        drive_cos_ghz=drive,
        phase_rad=np.deg2rad(cfg["phase_deg"]),
        target_voltage_v=voltage,
        diagops=diagops,
        states=states,
        index=index,
        dimension=size,
        metadata=meta,
    )


def prepare(model, initial):
    """Assign distinct dressed states to the computational labels by squared overlap."""
    en, vec = eigh(model["H_ghz"].toarray())
    labels = []
    rows = []
    for label in ("00", "10", "01", "11", "20", "02"):
        state = np.zeros(model["states"].shape[1], np.int8)
        state[0], state[-1] = map(int, label)
        idx = model["index"].get(state.tobytes())
        if idx is not None:
            rows.append(idx)
            labels.append(label)
    weights = abs(vec[rows, :]) ** 2
    # The coupled ground always means the lowest eigenvalue.
    _, assignment = linear_sum_assignment(-weights[1:, 1:])
    columns = np.r_[0, assignment + 1]
    indices = dict(zip(labels, columns))
    overlaps = {label: float(weights[i, indices[label]]) for i, label in enumerate(labels)}
    e = {k: float(en[j] - en[0]) for k, j in indices.items()}
    transitions = dict(
        source_ghz=e["10"],
        target_ghz=e["01"],
        target_given_source_ghz=e["11"] - e["10"] if "11" in e else None,
        source_alpha_mhz=1000 * (e["20"] - 2 * e["10"]) if "20" in e else None,
        target_alpha_mhz=1000 * (e["02"] - 2 * e["01"]) if "02" in e else None,
        conditional_shift_khz=1e6 * (e["11"] - e["10"] - e["01"]) if "11" in e else None,
        overlaps=overlaps,
    )
    label = "10" if initial == "excited" else "00"
    i = indices[label]
    model["initial_state"] = vec[:, i].astype(complex)
    model["initial_energy_ghz"] = float(en[i])
    model["metadata"].update(initial_label=label, static=transitions)
    return transitions
