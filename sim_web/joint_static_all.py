"""Zero-drive test for every nonredundant nested space and every prefix from 1 to 21."""
from joint_static import *
from joint_accept import require
from joint_scan import axes


def verify_all():
    assert_frozen(D / "protocol.json", physics())
    home = D / "static_windows"
    assert_frozen(
        home / "settings.json",
        dict(
            config=dev,
            order=order,
            source={q: sha((F / q).read_bytes()) for q in ["joint_static.py", "joint_static_all.py"]},
            protocol=sha((D / "protocol.json").read_bytes()),
        ),
    )
    summary = []
    for m in range(1, 22):
        series = axes(m, *hi_spec)
        rows = {}
        for axis, cs in series.items():
            expect(all(a["dim"] < b["dim"] for a, b in zip(cs, cs[1:])), "non-increasing dimensions")
            for c in cs:
                spec = [c[k] for k in "dlkb"]
                if c["tag"] in rows:
                    continue
                f = home / (c["tag"] + ".json")
                sample = frozen_static(m, spec, f)
                expect(sample["ids"] == sorted(order[:m]) and sample["spec"] == spec, "wrong static case")
                expect(sample["full_dimension"] == c["dim"], "wrong dimension")
                rows[c["tag"]] = sample

        def span(keys):
            return max(rows[k]["max_hz"] for k in keys) - min(rows[k]["min_hz"] for k in keys)

        width = span(list(rows))
        limits = {a: span([c["tag"] for c in cs]) for a, cs in series.items()}
        summary.append(
            dict(
                m=m,
                count=len(rows),
                ids=sorted(order[:m]),
                window_hz=width,
                window_pass=bool(width <= LIMITS["fp"]),
                axes=limits,
                nominal=rows[case(m, *hi_spec)["tag"]]["mid_hz"],
            )
        )
        print(m, len(rows), width, limits, flush=True)
        dump(home / "progress.json", summary)
    dump(home / "summary.json", summary)


if __name__ == "__main__":
    verify_all()
