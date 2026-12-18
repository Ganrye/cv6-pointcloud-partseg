"""Run fixed local admission policies against frozen whole-object decisions."""
import sys
import numpy as np
import torch
from admission import (OUT,CACHE,PLAN,read,sha,setup,fingerprint,prepare,write,
                       TRACKS,cpu,metrics,dump)
from evaluate_spatial import compare,evidence as counts


def alternatives(rule):
    # Extra controls, never used in the parameter search.
    known = rule.whole[:,None,:]
    strong = rule.support>=4
    # At most one locally qualified patch per novel label. Break ties by patch order.
    score = rule.votes.mean(2).masked_fill(~strong,-1)
    best = torch.zeros_like(strong).scatter_(1,score.argmax(1,keepdim=True),True)
    yield "single4",rule.apply(known | (strong&best))
    # Require corroboration from the old branch in the same region.
    yield "local2_prior",rule.decide(2,2,1.,.15)
    yield "local4_prior",rule.decide(4,4,1.,.15)


def diagnostics(ev,prev,now,src,dest):
    pred,hits = src[1],src[2]
    after,new_iou = dest[1],dest[2]
    z = compare(ev,prev,now,src,dest)
    absent = ev.gt==0
    return dict(**z,changed=int((prev!=now).sum()),objects=int((prev!=now).any(1).sum()),
                absent_fixed=int((absent&(pred>0)&(after==0)).sum()),
                absent_created=int((absent&(pred==0)&(after>0)).sum()),
                zero_fixed=int((ev.small&(hits==0)&(new_iou>0)).sum()),
                zero_created=int((ev.small&(hits>0)&(new_iou==0)).sum()))


@torch.no_grad()
def evaluate(stage):
    if stage not in ("review","test"):
        raise ValueError(stage)
    setup()
    lock = read(PLAN)
    assert fingerprint()==lock["hashes"] and sha(OUT/"grid.csv")==lock["grid_hash"]
    assert sha(OUT/"admission.py")==lock["source"]
    ev,rules = prepare(stage)
    print(stage,"previous predictions matched",flush=True)
    scores,changes,cats,examples,all_preds = [],[],[],[],{}
    for track in TRACKS:
        rule = rules[track]
        preds = rule.baselines.copy()
        preds.update({key:cpu(v) for key,v in alternatives(rule)})
        chosen = cpu(rule.decide(**lock["config"]))
        if not lock["eligible_pairs"]:
            assert np.array_equal(chosen,preds["local4"])
        else:
            preds["selected"] = chosen
        prior = preds["whole4"]
        assert np.all((preds["local4"]==prior)|(preds["local4"]==preds["shape"]))
        inside = rule.inside.cpu().numpy()
        details = {}
        for name,p in preds.items():
            assert (p<ev.k[:,None]).all() and np.all(inside|(p==preds["shape"]))
            all_preds[track+"_"+name] = p
            details[name] = counts(ev,p)
            stats,n,iou = details[name]
            scores.append(dict(track=track,method=name,**metrics(ev,p),
                               absent_points=int(n[ev.gt==0].sum()),
                               small_extra_points=int(((p!=ev.y)&np.take_along_axis(ev.small,p,axis=1)).sum())))
            for k,cat in enumerate(ev.categories):
                use = ev.c==k
                small = ev.small[use]
                absent = ev.gt[use]==0
                cats.append(dict(track=track,method=name,category=cat,n=use.sum(),
                                 instance=100*stats[use,0].mean(),small_n=int(small.sum()),
                                 small=100*iou[use][small].mean() if small.any() else "",
                                 missed=((n[use]==0)&small).sum(),zero_hit=((iou[use]==0)&small).sum(),
                                 absent_fp=((n[use]>0)&absent).sum(),absent_points=n[use][absent].sum()))
        for name,p in preds.items():
            if name in ("shape","direct","whole4","whole6","closed"):
                continue
            refs = ["whole4","whole6"] if name=="local6" else ["whole4"]
            for ref in refs:
                changes.append(dict(track=track,method=name,reference=ref,
                                    **diagnostics(ev,preds[ref],p,details[ref],details[name])))
        if stage=="test":
            report = ["whole4","local4","local6","local_all","corroborated",
                      "single4","local2_prior","local4_prior"]
            changed = np.zeros_like(ev.small)
            for name in report:
                changed |= (details[name][1]!=details["whole4"][1])|(details[name][2]!=details["whole4"][2])
            for i,j in zip(*np.nonzero((changed|ev.small)&ev.legal)):
                oid,cat = ev.meta["objects"][i]
                item = dict(track=track,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j],
                            small=bool(ev.small[i,j]),changed=bool(changed[i,j]))
                for key in report:
                    item[key+"_n"] = details[key][1][i,j]
                    item[key+"_hits"] = int(((preds[key][i]==j)&(ev.y[i]==j)).sum())
                    item[key+"_iou"] = details[key][2][i,j]
                examples.append(item)
        print(track,"done",flush=True)
    write(stage+".csv",scores)
    write(stage+"_changes.csv",changes)
    write(stage+"_categories.csv",cats)
    if examples:
        write("test_parts.csv",examples)
    np.savez_compressed(CACHE/(stage+".npz"),**all_preds)
    assert fingerprint()==lock["hashes"]
    dump(CACHE/(stage+".json"),dict(source=sha(OUT/"evaluate.py"),selection=sha(PLAN)))


if __name__=="__main__":
    evaluate(sys.argv[1])
