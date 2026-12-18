"""Post-test diagnostic only. Apply probability to both mean and dispersion."""
import numpy as np
from score import ROOT,CACHE,LOCK,read,TRACKS,setup,actions,apply,best_choice,context,metrics,check,write
from evaluate_spatial import compare,evidence as counts


def run(stage):
    ev = context(stage)
    lock = read(LOCK)
    assert check()==lock["prior"]
    rows,pairs,outputs = [],[],{}
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as prev:
        for t in TRACKS:
            cfg = lock["selected"][t]
            with np.load(CACHE/f"{stage}_{t}_decision.npz") as s:
                p = s["prob"]
                score = p**cfg["alpha"]*(s["mean"]-cfg["beta"]*s["sd"])-cfg["lam"]*(1-p)*s["risk"]
                choice = best_choice(s["index"],score,ev.n,5,0.)
            pred = apply(z[t+"_options"],z["region"],choice)
            outputs[t] = pred
            rows.append(dict(track=t,**metrics(ev,pred)))
            for ref in ("fixed","adaptive"):
                a = prev[t+"_"+ref]
                pairs.append(dict(track=t,reference=ref,**compare(ev,a,pred,counts(ev,a),counts(ev,pred))))
    np.savez_compressed(CACHE/(stage+"_sensitivity.npz"),**outputs)
    write(stage+"_sensitivity.csv",rows)
    write(stage+"_sensitivity_paired.csv",pairs)
    print(stage,rows,flush=True)


if __name__=="__main__":
    setup()
    for stage in ("review","test"):
        run(stage)
