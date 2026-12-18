"""Post-hoc sensitivity check. No refitting or selection from the test results."""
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
            candidates = z[t+"_options"]
            recent = {name:archive[t+"_"+name] for name in ("whole4","full","full_scaled_zero","two","multi")}
            with np.load(CACHE/f"{stage}_{t}_choices.npz") as s:
                index = s["index"]
                score = s["mean"]-s["sd"]*cfg["penalty"]
                peak = z[t+"_x"][:,-2]
                assert (peak<=1.00001).all() and (peak>=0).all()
                assert np.array_equal(s["choice"],best_choice(index,score,ev.n,5,cfg["cut"]))
                for floor in (.005,.05):
                    valid = (index[:,2]<=2)|(peak>=floor)
                    choice = best_choice(index[valid],score[valid],ev.n,5,cfg["cut"])
                    result = apply(candidates,z["region"],choice)
                    assert np.all((result==candidates[:,0])|(z["region"]<32))
                    recent[str(floor)] = result
                    rows.append(dict(track=t,floor=floor,rank_actions=int((choice>2).sum()),**metrics(ev,result)))
            for name,refs in [("two",("whole4","full","full_scaled_zero")),("0.005",("multi",)),("0.05",("multi","two"))]:
                for ref in refs:
                    a,b = recent[ref],recent[name]
                    pairs.append(dict(track=t,method=name,reference=ref,**compare(ev,a,b,counts(ev,a),counts(ev,b))))
    write(stage+"_support.csv",rows)
    write(stage+"_support_paired.csv",pairs)
    print(stage,"support checks done",flush=True)


if __name__=="__main__":
    setup()
    for stage in ("review","test"):
        check(stage)
