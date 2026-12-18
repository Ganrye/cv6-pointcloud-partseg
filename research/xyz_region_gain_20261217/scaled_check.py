"""Paired uncertainty for the two precomputed scaled zero-cut controls. No selection."""
import numpy as np
from gain_data import CACHE,TRACKS,MODES,setup
from gain_net import dataset,write,TRAINED,read
from assess_gain import context,Actions,counts,compare,metrics


def report(stage):
    ev = context(stage)
    pairs,seeds = [],[]
    with np.load(CACHE/(stage+"_predictions.npz")) as pred,dataset(stage) as z:
        for track in TRACKS:
            ref = pred[track+"_whole4"]
            a = counts(ev,ref)
            for mode in MODES:
                p = pred[track+"_"+mode+"_scaled_zero"]
                actions = Actions(z,track,mode)
                assert np.array_equal(actions.apply(actions.decisions("scaled",0)),p)
                for seed,est in zip(read(TRAINED)["seeds"],actions.values["scaled"]):
                    seeds.append(dict(track=track,mode=mode,seed=seed,**metrics(ev,actions.apply(est>0))))
                b = counts(ev,p)
                pairs.append(dict(track=track,mode=mode,reference="whole4",**compare(ev,ref,p,a,b),
                              absent_removed=int(((ev.gt==0)&(a[1]>0)&(b[1]==0)).sum()),
                              absent_created=int(((ev.gt==0)&(a[1]==0)&(b[1]>0)).sum()),
                              zero_fixed=int((ev.small&(a[2]==0)&(b[2]>0)).sum()),
                              zero_created=int((ev.small&(a[2]>0)&(b[2]==0)).sum())))
    write(stage+"_scaled_paired.csv",pairs)
    write(stage+"_scaled_seeds.csv",seeds)
    print(stage,"scaled checks complete",flush=True)


if __name__=="__main__":
    setup()
    for stage in ("review","test"):
        report(stage)
