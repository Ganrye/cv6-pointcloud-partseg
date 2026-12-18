"""Route whole objects to different architectures, using tune-only decisions."""
import numpy as np
from compare import load_gate, average, ci
from experiment import BASE, SEEDS, Split, Evaluation, read, setup, scores
from experts import DEST, CACHE, CUT, csv_out, dump, route_set
from routes import SCHEMES


def main():
    setup()
    val = Split("val")
    protocol = read(BASE/"protocol.json")
    routes = route_set(val,read(DEST/"protocol.json")["median"])
    tune = Evaluation(val,protocol["tune"])
    x = val.inputs("silu")
    masks = {}
    for seed in SEEDS:
        old = scores(load_gate("silu",seed,40),x)[0] > .20
        new = np.load(CACHE/f"unchanged_{seed}.npy") > CUT
        masks[seed] = old, new
    gain = np.mean([tune.result(new[tune.mask])[1] - tune.result(old[tune.mask])[1]
                    for old,new in masks.values()],axis=0)
    plan = {"always189": [], "large189": [0], "small189": [1]}
    keys = {"always189":"typical_size","large189":"typical_size","small189":"typical_size"}
    for scheme in SCHEMES[1:]:
        group = routes[scheme][tune.ids]
        plan[scheme] = [int(g) for g in np.unique(group) if gain[group==g].mean()<0]
        keys[scheme] = scheme
    dump("hybrid_plan.json",dict(use40=plan,otherwise=189,keys=keys))
    rows = []
    for split in ("tune","review"):
        ev = Evaluation(val,protocol[split])
        for name, which in plan.items():
            switch = np.isin(routes[keys[name]],which)
            stats, objects = [], []
            for old,new in masks.values():
                use = np.where(switch[val.objects],old,new)
                m, obj = ev.result(use[ev.mask])
                stats.append(m)
                objects.append(obj)
            mean_obj = np.mean(objects,axis=0)
            if name == "always189":
                ref = mean_obj
            delta = mean_obj-ref
            lo,hi = ci(delta,ev.c)
            rows.append(dict(split=split,scheme=name,using40=int(switch[ev.ids].sum()),
                             **average(stats),delta_pp=float(delta.mean()),lo=lo,hi=hi))
    csv_out("hybrid.csv",rows)
    print(plan)
    for r in rows:
        if r["split"]=="review":
            print(r)


if __name__=="__main__":
    main()
