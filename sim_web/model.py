"""One fixed capacitive circuit. Project the Lagrangian before inverting the capacitance."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
import basis as mm
import circuit as pp
from scipy.optimize import linear_sum_assignment


def joint_product(states, index, op0, op1, coefficient):
    rows = []
    cols = []
    values = []
    for col, old in enumerate(states):
        state = old.copy()
        a = int(old[0])
        b = int(old[-1])
        for dest0 in np.flatnonzero(abs(op0[:, a]) > 1e-14):
            state[0] = dest0
            for dest1 in np.flatnonzero(abs(op1[:, b]) > 1e-14):
                state[-1] = dest1
                row = index.get(state.tobytes())
                if row is not None:
                    rows.append(row)
                    cols.append(col)
                    values.append(coefficient * op0[dest0, a] * op1[dest1, b])
    return coo_matrix((values, (rows, cols)), shape=(len(states), len(states))).tocsr()


def build(
    cfg,
    ids,
    *,
    n_cells=4096,
    levels=4,
    bus_levels=4,
    total_cutoff=4,
    field_cap=2,
    max_dimension=400
):
    cfg = pp.ParentConfig(**cfg)
    net = pp.assemble(cfg, n_cells)
    ids = list(ids)
    modes = pp.line_modes(net, max(ids))
    use = np.array(ids) - 1
    beta = net["physical"]["beta"]
    u = modes["field_flux_basis_u"][[0, -1]][:, use]
    w = beta[:, None] * u
    # Fixed total line charge. Its constant-flux direction still contributes to Mqq.
    w0 = beta / np.sqrt(net["field_S_diagonal_F"].sum())
    invcq = 1 / net["physical"]["junction_clamped_total_capacitance_F"]
    mat = np.diag(invcq) + np.outer(w0, w0) + w @ w.T
    loc = []
    q01 = modes["reference_Q01_C"]
    for j, ref in enumerate(modes["local"]):
        q = ref["Q"][:levels, :levels]
        # Project Q squared after squaring in the original charge basis.
        h = 0.5 * mat[j, j] * ref["Q2"] / pp.H / 1e9 - net["physical"]["EJ_GHz"][j] * ref["cosine"]
        h = h[:levels, :levels]
        loc.append(
            dict(
                charge_normalized=q / q01[j],
                local_hamiltonian_ghz=h,
                energies_ghz=h.diagonal().real,
            )
        )
    A = cfg.drive_charge_product_C
    par = dict(
        local=loc,
        mode_indices=ids,
        frequencies_ghz=modes["frequency_GHz"][use],
        source_g_mhz=modes["source_g_MHz"][use],
        target_g_mhz=modes["target_g_signed_MHz"][use],
        target_charge_voltage_operator=mat[1, 1] * modes["local"][1]["Q"][:levels, :levels],
        source_local_drive_cosine_ghz=-A * mat[0, 0] * q01[0] / pp.H / 1e9,
        target_voltage_field_v=modes["target_voltage_field_coeff_V"][use],
        field_drive_cosine_ghz=modes["field_drive_cosine_GHz"][use],
    )
    mod = mm.build(par, levels, bus_levels, total_cutoff, field_cap, max_dimension)
    qs, qt = [entry["charge_normalized"] for entry in loc]
    source = mm._restricted_one(mod["states"], mod["index"], 0, qs)
    target = mm._restricted_one(mod["states"], mod["index"], len(ids) + 1, qt)
    mod["H_ghz"] += joint_product(
        mod["states"], mod["index"], qs, qt, mat[0, 1] * q01.prod() / pp.H / 1e9
    )
    mod["drive_cos_ghz"] += (-A * mat[0, 1] * q01[1] / pp.H / 1e9) * target
    mod["target_voltage_v"] += mat[0, 1] * q01[0] * source
    mod["target_voltage_explicit_cosine_v"] = -A * mat[1, 0]
    h = mod["H_ghz"]
    if np.max(abs(h.data.imag), initial=0) < 1e-13:
        mod["H_ghz"] = h.real.tocsr()
    mod["metadata"].update(
        effective_Mqq_per_F=mat.tolist(),
        physical_drive_charge_product_c=A,
        source_local_drive_cosine_ghz=par["source_local_drive_cosine_ghz"],
        n_distributed_cells=n_cells,
        hamiltonian_nnz=mod["H_ghz"].nnz,
    )
    return mod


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
        overlaps=overlaps,
    )
    label = "10" if initial == "excited" else "00"
    i = indices[label]
    model["initial_state"] = vec[:, i].astype(complex)
    model["initial_energy_ghz"] = float(en[i])
    model["metadata"].update(initial_label=label, static=transitions)
    return transitions
