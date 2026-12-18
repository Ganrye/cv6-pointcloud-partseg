"""Post-review diagnostic. Remove rank 3 only, without changing the learned scores."""
import numpy as np
from propose_labels import TRACKS,CACHE,read,write,setup
from fit_choice import actions
from evaluate_choices import context,PLAN,apply,metrics,counts,compare,best_choice


def check(stage):
    ev = context(stage)
    rows,pairs = [],[]
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as archive:
        for t in TRACKS:
            cfg = read(PLAN)["chosen"][t]
            with np.load(CACHE/f"{stage}_{t}_choices.npz") as s:
                score = s["mean"]-s["sd"]*cfg["penalty"]
                selected = best_choice(s["index"],score,ev.n,4,cfg["cut"])
                original = s["choice"]
                assert np.all((original==5)|(selected==original))
            pred = apply(z[t+"_options"],z["region"],selected)
            ref = archive[t+"_multi"]
            rows.append(dict(track=t,method="drop_rank3",**metrics(ev,pred)))
            pairs.append(dict(track=t,reference="multi",**compare(ev,ref,pred,counts(ev,ref),counts(ev,pred))))
    write(stage+"_drop_rank3.csv",rows)
    write(stage+"_drop_rank3_paired.csv",pairs)
    print(stage,rows,flush=True)


if __name__=="__main__":
    setup()
    for stage in ("review","test"):
        check(stage)
