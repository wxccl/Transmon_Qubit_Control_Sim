"""Count consecutive one-axis increments without pooling backgrounds or crossing gaps."""
import json
from collections import defaultdict
from three_summary import rows
from three_resume import BASE, js


def counts(data, reference=None):
    answer = {}
    for i, name in enumerate(("d","L","K","B")):
        groups = defaultdict(list)
        def background(spec):
            return spec[:i] + spec[i+1:]
        for spec, record in data.items():
            groups[background(spec)].append(spec)
        longest = 0
        pairs = []
        for fixed, specs in groups.items():
            if reference is not None and fixed != background(reference):
                continue
            specs.sort()
            for start, a in enumerate(specs):
                if reference is not None and a[i] > reference[i]:
                    break
                for end in range(start+1,len(specs)):
                    b, prev = specs[end], specs[end-1]
                    if b[i] != prev[i]+1 or data[b]["dim"] <= data[prev]["dim"]:
                        break
                    span = js.stats([data[s] for s in specs[start:end+1]])
                    if end == start+1 and (reference is None or reference in (a,b)):
                        pairs.append(dict(start=a, stop=b, passed=span["passed"],
                                          shift_hz=data[b]["p"]["hz"]-data[a]["p"]["hz"]))
                    if not span["passed"]:
                        break
                    if reference is None or reference in specs[start:end+1]:
                        longest = max(longest, end-start)
        answer[name] = dict(longest=longest, pairs=pairs)
    return answer


def result(directory=None):
    data = {}
    for row in (rows() if directory is None else rows(directory)):
        if row[0] != 3 or not row[15]:
            continue
        s = tuple(row[2:6])
        r = js.read_result(js.case(3,*s))
        data[s] = dict(r,dim=row[6])
    return dict(complete_scans=len(data), baseline=BASE, baseline_present=BASE in data,
                including_baseline=counts(data,BASE), across_backgrounds_separately=counts(data))


if __name__ == "__main__":
    print(json.dumps(result(), indent=2))
