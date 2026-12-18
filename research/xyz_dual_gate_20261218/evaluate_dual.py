"""Run a frozen policy and its controls. Outcomes are measured after making decisions."""
import sys
import numpy as np
import torch
from dual import (ROOT,CACHE,PRIOR,TRACKS,OPTIONS,SEEDS,read,sha,FIT,setup,actions,
                  write,state,net_correct)
from policy import LOCK,Gate,context,metrics
from assess_gain import compare,counts
from gain_data import gain


def policies(g,selected):
    return {
        "old_multi":g.old_pred(),
        "old_two":g.old_pred(2),
        "reg_only":g.decide(0.,0.),
        "class_only":g.choose(g.p,.5),
        "both50":g.decide(.5,.5),
        "old_filtered":g.decide(**selected,old_reg=True),
        "dual_two":g.decide(.5,.5,limit=2),
        "dual":g.decide(**selected)
    }


def diagnostic(ev,g,t,choices):
    i,j,a = g.index.T
    change = np.zeros((ev.n,32,6),dtype=np.int16)
    delta = np.zeros((ev.n,32,6),dtype=np.float32)
    for start in range(0,ev.n,128):
        sl = slice(start,start+128)
        opt = torch.from_numpy(g.options[sl]).long()
        region,y,k = [torch.as_tensor(x[sl]).long() for x in (g.region,ev.y,ev.k)]
        for code in range(1,6):
            change[sl,:,code] = net_correct(opt[:,0],opt[:,code],region,y).numpy()
            delta[sl,:,code] = gain(opt[:,0],opt[:,code],region,y,k).numpy()*100
    correct = change[i,j,a]>0
    realized = delta[i,j,a]
    classifier,summary = [],[]
    for code,option in enumerate(OPTIONS,1):
        m = a==code
        good = correct[m]
        p = g.p[m]
        yes = p>=.5
        classifier.append(dict(track=t,option=option,n=int(m.sum()),positive=int(good.sum()),
                          predicted=int(yes.sum()),tp=int((yes&good).sum()),fp=int((yes&~good).sum()),
                          fn=int((~yes&good).sum()),brier=float(((p-good)**2).mean()),
                          prevalence=float(good.mean()),mean_confidence=float(p.mean())))
        for name,choice in choices.items():
            use = m&(choice[i,j]==a)
            vals = realized[use]
            count = int(use.sum())
            summary.append(dict(track=t,method=name,option=option,accepted=count,
                    net_points_improved=int(correct[use].sum()),point_delta=int(change[i[use],j[use],a[use]].sum()),
                    positive=int((vals>0).sum()),negative=int((vals<0).sum()),ties=int((vals==0).sum()),
                    avg_gain_pp=float(vals.mean()) if count else ""))
    return classifier,summary


def evaluate(stage):
    assert stage in ("review","test")
    setup()
    plan = read(LOCK)
    assert plan["previous"]==state() and plan["training"]==sha(FIT) and plan["grid"]==sha(ROOT/"grid.csv")
    ev = context(stage)
    scores,pairs,category,parts,cls,summary,seeds = [],[],[],[],[],[],[]
    preds = {}
    with actions(stage) as z,np.load(PRIOR/"cache"/(stage+"_predictions.npz")) as prev:
        for t in TRACKS:
            gate = Gate(z,t)
            cfg = plan["selected"][t]
            runs = policies(gate,cfg)
            labels = {key:item[0] for key,item in runs.items()}
            choices = {key:item[1] for key,item in runs.items()}
            for k,v in (("old_multi","multi"),("old_two","two")):
                assert np.array_equal(labels[k],prev[t+"_"+v])
            for key in ("whole4","full","full_scaled_zero"):
                labels[key] = prev[t+"_"+key]
            np.savez_compressed(CACHE/f"{stage}_{t}_decisions.npz",prob=gate.p,mean=gate.reg.mean(0),
                        sd=gate.reg.std(0),idx=gate.index,**choices)
            for seed_idx,seed in enumerate(SEEDS):
                pred,_ = gate.decide(**cfg,seed=seed_idx)
                seeds.append(dict(track=t,seed=seed,**metrics(ev,pred)))
            per_cls,per_option = diagnostic(ev,gate,t,choices)
            cls.extend(per_cls)
            summary.extend(per_option)
            tables = {}
            for name,p in labels.items():
                assert np.all((gate.region<32)|(p==gate.options[:,0])) and np.all(p<ev.k[:,None])
                preds[t+"_"+name] = p
                row = dict(track=t,method=name,**metrics(ev,p))
                scores.append(row)
                if name=="dual":
                    print(stage,t,row,flush=True)
                tables[name] = counts(ev,p)
                obj,n,iou = tables[name]
                for ic,cat in enumerate(ev.categories):
                    use = ev.c==ic
                    mask = ev.small[use]
                    category.append(dict(track=t,method=name,category=cat,n=int(use.sum()),
                             instance=100*obj[use,0].mean(),small_n=int(mask.sum()),
                             small=100*iou[use][mask].mean() if mask.any() else "",
                             missed=((n[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                             absent_fp=((n[use]>0)&(ev.gt[use]==0)).sum()))
            for method,refs in (("dual",("old_multi","old_two","reg_only","both50","whole4")),
                                ("both50",("old_multi","reg_only")),("dual_two",("old_two",))):
                for ref in refs:
                    a,b = tables[ref],tables[method]
                    pairs.append(dict(track=t,method=method,reference=ref,
                            **compare(ev,labels[ref],labels[method],a,b),
                            absent_removed=((ev.gt==0)&(a[1]>0)&(b[1]==0)).sum(),
                            absent_created=((ev.gt==0)&(a[1]==0)&(b[1]>0)).sum(),
                            zero_fixed=(ev.small&(a[2]==0)&(b[2]>0)).sum(),
                            zero_created=(ev.small&(a[2]>0)&(b[2]==0)).sum()))
            if stage=="test":
                for i,j in zip(*np.nonzero(ev.small|((ev.gt==0)&ev.legal))):
                    oid,cat = ev.objects[i]
                    item = dict(track=t,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
                    for key in ("old_multi","old_two","reg_only","both50","dual_two","dual"):
                        item[key+"_n"] = tables[key][1][i,j]
                        item[key+"_hit"] = int(((ev.y[i]==j)&(labels[key][i]==j)).sum())
                        item[key+"_iou"] = tables[key][2][i,j]
                    parts.append(item)
    for suffix,rows in [("",scores),("_paired",pairs),("_categories",category),("_parts",parts),
                        ("_classification",cls),("_actions",summary),("_seeds",seeds)]:
        if rows:
            write(stage+suffix+".csv",rows)
    np.savez_compressed(CACHE/(stage+"_predictions.npz"),**preds)
    assert plan["previous"]==state()


if __name__=="__main__":
    evaluate(sys.argv[1])
