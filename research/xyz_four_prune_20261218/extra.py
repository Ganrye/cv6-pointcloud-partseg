"""Follow-up combinations inspired by review only. Evaluate separately."""
import sys
import torch
import numpy as np
from ablate import (CONFIG,Branches,ROOT,OUT,plancheck,sha,dump,read,write,setup,context,metrics)

EXTRA={
    "shared_presence":("shared","presence","closed"),
    "shared_presence_simple_geo":("shared","presence","no_boost"),
    "shared_shape":("shared","shape","closed"),
    "shared_no_boost":("shared","no_boost","closed"),
    "no_spatial_no_four_mirror":("no_sym","presence","closed"),
    "shared_presence_no_geo":("shared","presence","off"),
    "no_spatial_no_mirrors":("neither","presence","closed"),
    "no_spatial_no_geo_boost":("dual","presence","no_boost"),
}
PLAN=ROOT/"supplement.json"


@torch.no_grad()
def run(stage):
    setup()
    assert stage in ("tune","review","test")
    plancheck()
    CONFIG.clear()
    CONFIG.update(EXTRA)
    if stage=="test":
        assert read(PLAN)["code"]==sha(ROOT/"extra.py")
    runner=Branches(stage)
    out=runner.run()
    ev=context(stage)
    rows=[dict(method=k,**metrics(ev,v)) for k,v in out.items()]
    np.savez_compressed(OUT/f"{stage}_extra.npz",**out)
    write(stage+"_extra.csv",rows)
    if stage=="review":
        import csv
        with (ROOT/"tune_extra.csv").open(encoding="utf-8-sig") as f:
            tune={r["method"]:float(r["instance"]) for r in csv.DictReader(f)}
        best=max(rows,key=lambda r:tune[r["method"]]+r["instance"])
        print("supplement",best,flush=True)
        if PLAN.exists():
            raise FileExistsError(PLAN)
        dump(PLAN,dict(code=sha(ROOT/"extra.py"),selected=best["method"],settings=EXTRA))


if __name__=="__main__":
    run(sys.argv[1])
