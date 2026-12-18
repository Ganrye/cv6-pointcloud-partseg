"""Select on 930 validation-tune objects. Do not read review/test predictions."""
from itertools import product
import torch
from common import LOCK, setup, load, identity, measure, save_csv, save_json
from soft import adjust


def grid():
    for protect,power in ((0,1),(2,1),(0,2),(2,2)):
        for penalty,boost in product((.25,.5,1.,2.,4.),(0.,.5,1.,1.5,2.)):
            yield dict(penalty=penalty,protect=protect,power=power,boost=boost)
    for boost in (.5,1.,1.5,2.):
        yield dict(penalty=0.,protect=0,power=1,boost=boost)


@torch.no_grad()
def main():
    setup()
    if LOCK.exists():
        raise FileExistsError("Selection is already locked. Use report.py.")
    hashes = identity()
    ev,p,_,base = load("tune")
    controls = {k:measure(ev,v) for k,v in base.items()}
    print("controls",controls)
    anchor = controls["no_presence"]
    rows = []
    for i,cfg in enumerate(grid()):
        prob = adjust(p,ev.exists,**cfg)
        pred = prob.argmax(2).cpu().numpy()
        m = measure(ev,pred)
        ok = m["missed"]<=anchor["missed"] and m["small"]>=anchor["small"]
        rows.append(dict(id=i,**cfg,**m,eligible=bool(ok)))
    def choose(pool):
        return max(pool,key=lambda r:(r["instance"],-r["missed"],r["small"]))
    choices = dict(
        simple=choose(r for r in rows if not r["protect"] and not r["boost"] and r["power"]==1),
        protected=choose(r for r in rows if r["protect"] and not r["boost"]),
        overall=choose(rows),
        balanced=choose(r for r in rows if r["eligible"]),
        recall=choose(r for r in rows if r["missed"]==min(s["missed"] for s in rows)))
    keys = ("penalty","protect","power","boost")
    plan = dict(n=ev.n,hashes=hashes,controls=controls,
                primary="balanced",settings={k:{a:r[a] for a in keys} for k,r in choices.items()},
                selected=choices)
    save_csv("tune.csv",rows)
    assert identity()==hashes
    save_json(LOCK,plan)
    for name,r in choices.items():
        print(name,r)


if __name__=="__main__":
    main()
