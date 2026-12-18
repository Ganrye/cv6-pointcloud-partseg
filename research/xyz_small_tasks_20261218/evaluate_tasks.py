"""Replay locked controls and ablations, then measure merged predictions."""
import sys
import numpy as np
import torch
from targets import ROOT,PREV,CACHE,TRACKS,SEEDS,actions,write,outcomes
from select_tasks import Study,locked,context,metrics
from assess_gain import counts,compare


def variants(s,cfg,out,plain):
    w = cfg["weighted"]
    full = s.score(out,w)
    return {
        "weighted":full,
        "plain":s.score(plain,cfg["plain"]),
        "plain_same":s.score(plain,w),
        "no_small":s.score(out,dict(w,small=0.)),
        "no_restore":s.score(out,dict(w,recovery=0.)),
        "no_fp":s.score(out,dict(w,fp=0.)),
        "base_only":s.score(out,dict(w,small=0.,recovery=0.,fp=0.)),
        "novel_only":np.where(s.x[:,4]>0,full,s.raw),
        "blend":.5*(full+s.raw)
    }


def labels(s,ev):
    # Used exclusively for the post-decision diagnostics.
    table = np.empty((ev.n,32,5,5),np.float32)
    for start in range(0,ev.n,192):
        sl = slice(start,start+192)
        opts,r,y,k = [torch.as_tensor(a[sl]).long() for a in (s.options,s.region,ev.y,ev.k)]
        for a in range(5):
            table[sl,:,a] = outcomes(opts[:,0],opts[:,a+1],r,y,k).numpy()
    i,j,a = s.index.T
    return table[i,j,a-1]


def describe(s,t,ev,outs,choices):
    y = labels(s,ev)
    i,j,a = s.index.T
    novel = s.x[:,4]>0
    rows = []
    for mode,out in outs.items():
        pred = out.mean(0)
        accept = choices[mode][i,j]==a
        restore = y[:,2]>0
        add = y[:,3]>0
        small = y[:,1]!=0
        rows.append(dict(track=t,method=mode,n=len(i),accepted=int(accept.sum()),
            gain_mae_pp=np.abs(y[:,0]*100-pred[:,0]).mean(),
            small_changed_n=small.sum(),small_changed_mae_pp=np.abs(y[small,1]*100-pred[small,1]).mean(),
            novel=novel.sum(),novel_accepted=(novel&accept).sum(),
            recovery_brier=np.mean((y[novel,2]-pred[novel,2])**2),
            false_add_brier=np.mean((y[novel,3]-pred[novel,3])**2),
            recoverable_actions=restore.sum(),recoverable_gain_positive=(restore&(y[:,0]>0)).sum(),
            recoverable_pred_positive=(restore&(pred[:,0]>0)).sum(),
            recovery_accepted=(restore&accept).sum(),false_add_accepted=(add&accept).sum(),
            false_add_total=add.sum(),small_gain_accepted=((y[:,1]>0)&accept).sum(),
            small_loss_accepted=((y[:,1]<0)&accept).sum()))
    return rows


def evaluate(stage):
    assert stage in ("review","test")
    plan = locked()
    ev = context(stage)
    rows,pairs,bycat,parts,seeds,diag = [],[],[],[],[],[]
    archive = {}
    with actions(stage) as z,np.load(PREV/"cache"/(stage+"_predictions.npz")) as old:
        for t in TRACKS:
            s = Study(z,t,ev.k)
            cfg = plan[t]
            out,plain = s.predict("weighted"),s.predict("plain")
            runs = variants(s,cfg,out,plain)
            preds = {k:old[t+"_"+k] for k in ("old_two","fixed","raw","adaptive")}
            assert np.array_equal(s.fixed,preds["fixed"])
            assert np.array_equal(s.choose(s.raw)[0],preds["raw"])
            choices = {}
            for name,value in runs.items():
                preds[name],choices[name] = s.choose(value)
            for index,seed in enumerate(SEEDS):
                for mode,v in (("weighted",out),("plain",plain)):
                    p,_ = s.choose(s.score(v[index:index+1],cfg[mode]))
                    seeds.append(dict(track=t,method=mode,seed=seed,**metrics(ev,p)))
            np.savez_compressed(CACHE/f"{stage}_{t}_actions.npz",**choices)
            diag.extend(describe(s,t,ev,dict(weighted=out,plain=plain),choices))
            tables = {}
            for name,p in preds.items():
                assert (p<ev.k[:,None]).all() and ((s.region<32)|(p==s.options[:,0])).all()
                archive[t+"_"+name] = p
                row = dict(track=t,method=name,**metrics(ev,p))
                rows.append(row)
                if name in ("weighted","plain","raw","novel_only","blend"):
                    print(stage,row,flush=True)
                tables[name] = counts(ev,p)
                values,n,iou = tables[name]
                for ic,cat in enumerate(ev.categories):
                    use = ev.c==ic
                    mask = ev.small[use]
                    bycat.append(dict(track=t,method=name,category=cat,n=int(use.sum()),
                              instance=100*values[use,0].mean(),small_n=int(mask.sum()),
                              small=100*iou[use][mask].mean() if mask.any() else "",
                              missed=((n[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                              absent_fp=((n[use]>0)&(ev.gt[use]==0)).sum(),
                              absent_points=n[use][ev.gt[use]==0].sum()))
            for method,refs in (("weighted",("fixed","raw","adaptive","plain","plain_same","old_two")),
                               ("plain",("raw",)),("blend",("raw",)),("novel_only",("raw",))):
                for ref in refs:
                    a,b = tables[ref],tables[method]
                    pairs.append(dict(track=t,method=method,reference=ref,
                                **compare(ev,preds[ref],preds[method],a,b),
                                absent_removed=((ev.gt==0)&(a[1]>0)&(b[1]==0)).sum(),
                                absent_created=((ev.gt==0)&(a[1]==0)&(b[1]>0)).sum(),
                                zero_fixed=(ev.small&(a[2]==0)&(b[2]>0)).sum(),
                                zero_created=(ev.small&(a[2]>0)&(b[2]==0)).sum()))
            for i,j in zip(*np.nonzero(ev.small|((ev.gt==0)&ev.legal))):
                oid,cat = ev.objects[i]
                item = dict(track=t,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
                for key in ("fixed","raw","adaptive","plain","weighted","blend","novel_only"):
                    item[key+"_n"] = tables[key][1][i,j]
                    item[key+"_hit"] = int(((ev.y[i]==j)&(preds[key][i]==j)).sum())
                    item[key+"_iou"] = tables[key][2][i,j]
                parts.append(item)
    for suffix,items in [("",rows),("_paired",pairs),("_categories",bycat),("_heads",diag),
                         ("_parts",parts),("_seeds",seeds)]:
        write(stage+suffix+".csv",items)
    np.savez_compressed(CACHE/(stage+"_predictions.npz"),**archive)
    assert plan==locked()


if __name__=="__main__":
    evaluate(sys.argv[1])
