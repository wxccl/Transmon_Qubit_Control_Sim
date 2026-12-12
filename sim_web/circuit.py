"""Positive physical distributed parent shared by modal and spatial solvers.

Known 30cm coax geometry is fixed. Unknown endpoint CPW sections and coupling
capacitors are explicitly inferred. No empirical mode matrix is rotated into
a local network. All capacitance inverses below are exact local block inverses.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal


H = 6.62607015e-34
HBAR = H / (2 * np.pi)
E = 1.602176634e-19
PHIBAR = HBAR / (2 * E)
C0 = 299792458.0

TABLE_F = np.array([3.686, 3.984, 4.286, 4.586, 4.886])
TABLE_GS = np.array([11.6, 12.2, 13.2, 14.9, 15.7])
TABLE_GT = np.array([10.4, 11.7, 12.5, 14.0, 15.2])


@dataclass(frozen=True)
class ParentConfig:
    coax_length_m: float
    coax_epsilon_relative: float
    coax_inner_diameter_m: float
    coax_outer_inner_diameter_m: float
    source_CPW_delay_ns: float
    target_CPW_delay_ns: float
    source_CPW_Z_ohm: float
    target_CPW_Z_ohm: float
    source_coupling_capacitance_F: float
    target_coupling_capacitance_F: float
    source_EC_reference_GHz: float
    source_EJ_GHz: float
    target_EC_reference_GHz: float
    target_EJ_GHz: float
    source_bond_inductance_H: float
    target_bond_inductance_H: float
    drive_frequency_GHz: float
    drive_charge_product_C: float
    drive_capacitance_F: float
    drive_reference_n_cells: int
    drive_reference_u_MHz: float
    parameters_status: str

    def physical(self):
        velocity = C0 / np.sqrt(self.coax_epsilon_relative)
        impedance = (
            60
            / np.sqrt(self.coax_epsilon_relative)
            * np.log(self.coax_outer_inner_diameter_m / self.coax_inner_diameter_m)
        )
        cp = 1 / (velocity * impedance)
        lp = impedance / velocity
        ec = np.array([self.source_EC_reference_GHz, self.target_EC_reference_GHz])
        cq = E**2 / (2 * H * ec * 1e9)
        cc = np.array([self.source_coupling_capacitance_F, self.target_coupling_capacitance_F])
        shunt = cq - cc
        assert np.all(shunt > 0) and np.all(cc > 0)
        assert self.drive_capacitance_F < shunt[0]
        return dict(
            coax_speed_m_s=velocity,
            coax_impedance_ohm=impedance,
            coax_c_F_m=cp,
            coax_l_H_m=lp,
            coax_delay_ns=self.coax_length_m / velocity * 1e9,
            junction_clamped_total_capacitance_F=cq,
            junction_shunt_capacitance_F=shunt,
            coupling_capacitance_F=cc,
            beta=cc / cq,
            field_endpoint_Schur_load_F=cc * shunt / cq,
            EC_reference_GHz=ec,
            EJ_GHz=np.array([self.source_EJ_GHz, self.target_EJ_GHz]),
        )


def local_reference(ec, ej, d=6, ncut=25):
    n = np.arange(-ncut, ncut + 1)
    q = np.diag(2 * E * n)
    cosine = (np.eye(len(n), k=1) + np.eye(len(n), k=-1)) / 2
    val, u = eigh_tridiagonal(
        4 * ec * n * n, np.full(2 * ncut, -ej / 2), select="i", select_range=(0, d - 1)
    )
    delta = n[:, None] - n[None, :]
    theta = np.zeros(delta.shape, complex)
    mask = delta != 0
    theta[mask] = 1j * (-1.0) ** delta[mask] / delta[mask]
    w = u.astype(complex) * (1j ** np.arange(d))[None, :]
    for j in range(1, d):
        w[:, j] *= np.exp(-1j * np.angle(np.vdot(w[:, j - 1], theta @ w[:, j])))
    project = lambda a: w.conj().T @ a @ w
    Q = project(q)
    Q2 = project(q @ q)
    co = project(cosine)
    equal = (np.arange(d)[:, None] - np.arange(d)[None, :]) % 2 == 0
    Q[equal] = 0
    Q = 1j * (Q.imag - Q.imag.T) / 2
    return dict(
        Q=Q,
        Q2=(Q2 + Q2.conj().T) / 2,
        cosine=(co + co.conj().T) / 2,
        q01_C=float(abs(Q[0, 1])),
        energies_reference_GHz=val - val[0],
        EC_reference_GHz=ec,
        EJ_GHz=ej,
        charge_cutoff=ncut,
    )


def cell_partition(config, n_cells):
    p = config.physical()
    delays = np.array([config.source_CPW_delay_ns, p["coax_delay_ns"], config.target_CPW_delay_ns])
    z = np.array([config.source_CPW_Z_ohm, p["coax_impedance_ohm"], config.target_CPW_Z_ohm])
    assert int(n_cells) == n_cells and n_cells >= 6
    desired = n_cells * delays / sum(delays)
    count = np.maximum(2, np.floor(desired).astype(int))
    while sum(count) < n_cells:
        count[int(np.argmax(desired - count))] += 1
    while sum(count) > n_cells:
        eligible = np.where(count > 2)[0]
        i = eligible[np.argmax((count - desired)[eligible])]
        count[i] -= 1
    L = []
    Ccell = []
    sections = []
    for i in range(3):
        dt = delays[i] * 1e-9 / count[i]
        L.extend([z[i] * dt] * count[i])
        Ccell.extend([dt / z[i]] * count[i])
        sections.extend([i] * count[i])
        bond = (
            [config.source_bond_inductance_H, config.target_bond_inductance_H][i] if i < 2 else 0.0
        )
        if bond > 0:
            L.append(bond)
            Ccell.append(0.0)
            sections.append(3 + i)
    L = np.array(L)
    Ccell = np.array(Ccell)
    cl = np.zeros(len(L) + 1)
    cl[:-1] += Ccell / 2
    cl[1:] += Ccell / 2
    assert np.all(L > 0) and np.all(cl > 0)
    return dict(
        branch_L_H=L,
        line_node_capacitance_F=cl,
        cells_per_section=count,
        section_id=np.array(sections),
        distributed_n_cells=int(n_cells),
        n_branches=len(L),
        explicit_bond_branches=len(L) - int(n_cells),
    )


def assemble(config, n_cells=128):
    """Static local parent. Field has N+1 nodes and N nonuniform edges.

    n_cells counts distributed cells. Optional explicit bond L adds 2 edges.
    Canonical q_node=T*(Qs,p_edges,Qt); the cyclic total line charge is fixed0.
    """
    p = config.physical()
    a = cell_partition(config, n_cells)
    N = a["n_branches"]
    cl = a["line_node_capacitance_F"]
    cq = p["junction_clamped_total_capacitance_F"]
    cc = p["coupling_capacitance_F"]
    beta = p["beta"]
    S = cl.copy()
    S[0] += p["field_endpoint_Schur_load_F"][0]
    S[-1] += p["field_endpoint_Schur_load_F"][1]
    mq = 1 / cq + beta**2 / np.array([S[0], S[-1]])
    invS = 1 / S
    diag = np.r_[mq[0], invS[:-1] + invS[1:], mq[1]]
    off = np.r_[-beta[0] / S[0], -invS[1:-1], beta[1] / S[-1]]
    B = sparse.diags([-np.ones(N), np.ones(N)], [0, -1], shape=(N + 1, N), format="csr")
    # Verify incidence orientation: column i is -1 at i, +1 at i+1.
    assert abs(B[0, 0] + 1) < 1e-15 and abs(B[-1, -1] - 1) < 1e-15
    T = sparse.block_diag([np.ones((1, 1)), B, np.ones((1, 1))], format="csr")
    cdiag = np.r_[cq[0], cl, cq[1]]
    cdiag[1] += cc[0]
    cdiag[-2] += cc[1]
    C = sparse.diags(cdiag, format="lil")
    C[0, 1] = C[1, 0] = -cc[0]
    C[-1, -2] = C[-2, -1] = -cc[1]
    C = C.tocsr()
    Kfield = B @ sparse.diags(1 / a["branch_L_H"]) @ B.T
    K = sparse.block_diag(
        [
            np.array([[H * p["EJ_GHz"][0] * 1e9 / PHIBAR**2]]),
            Kfield,
            np.array([[H * p["EJ_GHz"][1] * 1e9 / PHIBAR**2]]),
        ],
        format="csr",
    )
    Mdual = sparse.diags([off, diag, off], [-1, 0, 1], format="csr")
    # Exact local node inverse, for independent sparse C M=I and T checks.
    mnode_diag = np.r_[mq[0], invS, mq[1]]
    Mnode = sparse.diags(mnode_diag, format="lil")
    Mnode[0, 1] = Mnode[1, 0] = beta[0] / S[0]
    Mnode[-1, -2] = Mnode[-2, -1] = beta[1] / S[-1]
    Mnode = Mnode.tocsr()
    eye_error = C @ Mnode - sparse.eye(N + 3, format="csr")
    canonical_error = T.T @ Mnode @ T - Mdual
    checks = dict(
        complete_C_inverse_max_error=float(max(abs(eye_error.data), default=0.0)),
        canonical_Mdual_max_relative_error=float(
            max(abs(canonical_error.data), default=0.0) / max(diag)
        ),
        minimum_positive_node_C_F=float(min(cl)),
        minimum_positive_branch_L_H=float(min(a["branch_L_H"])),
        minimum_shunt_capacitance_F=float(min(p["junction_shunt_capacitance_F"])),
    )
    assert checks["complete_C_inverse_max_error"] < 3e-13
    assert checks["canonical_Mdual_max_relative_error"] < 3e-15
    return dict(
        config=config,
        physical=p,
        **a,
        C_node_F=C,
        K_node_per_H=K,
        M_node_per_F=Mnode,
        T=T,
        field_S_diagonal_F=S,
        Mqq_per_F=mq,
        Mdual_diagonal_per_F=diag,
        Mdual_offdiagonal_per_F=off,
        M_dual_per_F=Mdual,
        branch_incidence=B,
        checks=checks
    )


def line_modes(net, n_modes=128):
    s = net["field_S_diagonal_F"]
    li = 1 / net["branch_L_H"]
    N = len(li)
    kd = np.r_[li, 0] + np.r_[0, li]
    ko = -li
    ad = kd / s * 1e-18
    ao = ko / np.sqrt(s[:-1] * s[1:]) * 1e-18
    count = min(int(n_modes), N)
    val, v = eigh_tridiagonal(ad, ao, select="i", select_range=(1, count), check_finite=False)
    omega = np.sqrt(val) * 1e9
    u = v / np.sqrt(s)[:, None]
    # Remove numerical contamination by the analytically known cyclic
    # constant-flux mode. Nonzero modes must have sum(S*u)=0 exactly.
    u -= np.sum(s[:, None] * u, axis=0)[None, :] / sum(s)
    u /= np.sqrt(np.sum(s[:, None] * u * u, axis=0))[None, :]
    u *= np.where(u[0] < 0, -1.0, 1.0)[None, :]
    pz = np.sqrt(HBAR * omega / 2)
    cfg = net["config"]
    p = net["physical"]
    loc = [local_reference(p["EC_reference_GHz"][j], p["EJ_GHz"][j], 6) for j in range(2)]
    q01 = np.array([x["q01_C"] for x in loc])
    beta = p["beta"]
    gz = beta[:, None] * q01[:, None] * u[[0, -1]] * pz[None, :] / H / 1e6
    A = cfg.drive_charge_product_C
    source_local_u = A * net["Mqq_per_F"][0] * q01[0] / H / 1e6
    field_drive = -A * beta[0] * u[0] * pz / H / 1e9
    kappa = beta[0] * u[0] * pz / (net["Mqq_per_F"][0] * q01[0])
    voltage_field = beta[1] * u[-1] * pz
    norm = u.T @ (s[:, None] * u)
    return dict(
        frequency_GHz=omega / (2 * np.pi) * 1e-9,
        source_g_MHz=gz[0],
        target_g_signed_MHz=gz[1],
        endpoint_u_per_sqrt_F=u[[0, -1]],
        mode_momentum_zpf_C_per_sqrt_F=pz,
        field_flux_basis_u=u,
        source_port_field_weights=kappa,
        source_local_drive_peak_MHz=source_local_u,
        field_drive_cosine_GHz=field_drive,
        source_local_drive_cosine_GHz=-source_local_u * 0.001,
        target_voltage_field_coeff_V=voltage_field,
        target_voltage_Q_coefficient_per_F=net["Mqq_per_F"][1],
        local=loc,
        reference_Q01_C=q01,
        field_C_orthonormality_max_error=float(np.max(abs(norm - np.eye(count)))),
    )
