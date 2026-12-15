"""Independent explicit-mode control. Reuse only matching verified records."""
import joint_scan as js
from joint_accept import replay


def config():
    c = js.case(2, 9, 10, 11, 9)
    return dict(c, ids=[15, 25], tag="pair_15_25_d9l10k11b9")


def run():
    c = config()
    js.bind(c)
    with js.lock(js.root(c) / "probe.lock"):
        js.finish(c, "cpu")
        result = replay(c)
        js.dump(js.root(c) / "audit.json", result)
        return result


if __name__ == "__main__":
    print(run())
