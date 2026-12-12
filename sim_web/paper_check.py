"""Independent static Eq. (1) benchmark. No drive parameters enter this calculation."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment, root
from threadpoolctl import threadpool_limits

# Independent transcription of Song et al., Table S1, modes 12 through 16.
TABLE_F = np.array([3.686, 3.984, 4.286, 4.586, 4.886])
TABLE_GS = np.array([11.6, 12.2, 13.2, 14.9, 15.7])
TABLE_GT = np.array([10.4, 11.7, 12.5, 14.0, 15.2])

HERE = Path(__file__).resolve().parent
TARGET = np.array([4.743, 4.698])
ALPHA = np.array([-0.237, -0.226])


def spectrum(f01, cutoff=4, field_cap=2):
    # Direct matrix elements in the occupation basis, independent of the web solver.
    states = [
        s for s in product(range(4), repeat=7) if sum(s) <= cutoff and sum(s[1:-1]) <= field_cap
    ]
    index = {s: i for i, s in enumerate(states)}
    H = np.zeros((len(states), len(states)))
    for i, s in enumerate(states):
        q = np.array([s[0], s[-1]])
        H[i, i] = q @ f01 + (q * (q - 1)) @ ALPHA / 2 + TABLE_F @ s[1:-1]
        for n in range(12, 17):
            j = n - 11
            for end, g in ((0, TABLE_GS[n - 12]), (-1, (-1) ** n * TABLE_GT[n - 12])):
                for dq, dn in product((-1, 1), repeat=2):
                    dest = list(s)
                    dest[end] += dq
                    dest[j] += dn
                    k = index.get(tuple(dest))
                    if k is not None:
                        H[k, i] = 0.001 * g * np.sqrt(max(dest[end], s[end]) * max(dest[j], s[j]))
    np.testing.assert_allclose(H, H.T, rtol=0, atol=1e-14)
    energy, v = eigh(H)
    ix = [index[(i, 0, 0, 0, 0, 0, j)] for i, j in ((1, 0), (0, 1), (1, 1))]
    weights = v[ix, 1:] ** 2
    _, columns = linear_sum_assignment(-weights)
    source, target, both = energy[1 + columns] - energy[0]
    return dict(
        input_source_target_ghz=list(f01),
        dimension=len(states),
        dressed_source_ghz=source,
        dressed_target_ghz=target,
        target_given_source_ghz=both - source,
        overlaps=weights[np.arange(3), columns].tolist(),
    )


def main():
    out = HERE.parent / "examples" / "paper_static.json"
    out.parent.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):

        def residual(f01):
            pair = spectrum(f01)
            return np.array([pair["dressed_source_ghz"], pair["dressed_target_ghz"]]) - TARGET

        fitted = root(residual, TARGET, tol=1e-11)
        if not fitted.success or max(abs(fitted.fun)) > 1e-9:
            raise RuntimeError("Could not identify bare parameters.")
        report = {
            "reference": "Song et al. supplementary Eq. (1) and Tables S1/S2",
            "interpretation": "K4_B2 and K5_B3 use table frequencies as bare. The fitted case matches two dressed transitions.",
            "levels": 4,
            "mode_states": 4,
            "mode_ids": [12, 13, 14, 15, 16],
            "K4_B2": spectrum(TARGET),
            "K5_B3": spectrum(TARGET, 5, 3),
            "fitted_K4_B2": spectrum(fitted.x),
        }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
