"""Read and replay finished points only. No solver or controller is started."""
import csv
import sys
from three_first import OUT, WINDOWS, js, audit


def rows():
    js.D = OUT
    protocol = js.read(OUT / "campaign.json")
    js.expect(protocol["physics"] == js.physics(), "different frozen experiment")
    for p in sorted((OUT / "scans").glob("*/result.json")):
        c = js.read(p.parent / "basis.json")
        js.expect(js.case(*(c[k] for k in "mdlkb")) == c, "unexpected basis")
        js.expect(p.parent == js.root(c), "unexpected directory")
        check = audit.replay(c)
        r = js.read_result(c)
        yield [c["m"], " ".join(map(str,c["ids"])), *(c[k] for k in "dlkb"), c["dim"],
               check["grid"], check["n"], r["p"]["hz"], r["p"]["value"],
               r["v"]["hz"], r["v"]["value"],r["dip"]["hz"],r["dip"]["value"],
               all(r[k]["ok"] for k,_,_ in js.METRICS), check["points"]]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("m,ids,d,L,K,B,dim,grid,solves,peak_Hz,mean_P,Vpeak_Hz,Vpeak_uV,Vdip_Hz,Vdip_uV,extrema_ok,points_sha256".split(","))
    writer.writerows(rows())
