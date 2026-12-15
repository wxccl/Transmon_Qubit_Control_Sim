"""Optional 18–21 mode and nine-level scans, kept separate from the frozen historical run."""
import copy
from convergence import CASES, GROUPS, MODE_ORDER, dimension
import joint_scan as js

NEW_ORDER = list(js.MODE_ORDER)
DEVICE = dict(js.CONFIG)
GROUPS2 = copy.deepcopy(GROUPS)
EXTRA = {}
for m, d, k, code in [
    (18, 4, 4, "modes"),
    (19, 4, 4, "modes"),
    (20, 4, 4, "modes"),
    (21, 4, 4, "modes"),
    (5, 9, 14, "levels"),
]:
    tag = f"M{m}_d{d}_L4_K{k}_B2"
    EXTRA[tag] = dict(js.case(m, d, 4, k, 2), tag=tag)
    GROUPS2[code]["keys"].append(tag)


def build(c):
    return js.get_model(c, DEVICE)


def run():
    # Use the same identity, full-grid and point checks as all other joint cases.
    from joint_accept import replay

    for c in EXTRA.values():
        js.bind(c)
        with js.lock(js.root(c) / "extension.lock"):
            js.finish(c)
            js.dump(js.root(c) / "audit.json", replay(c))


if __name__ == "__main__":
    run()
