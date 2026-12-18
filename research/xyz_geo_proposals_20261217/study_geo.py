"""The geometry masks and scores are computed before loading any baseline decisions."""
import csv
import numpy as np
import torch
from geometry import HERE,PREV,BASE,BANK,MODES,read,data,gpu,original,setup,dump
from train_geo import array,predict
from spatial import Study,adjust
from audit_results import compute
from select_settings import metrics

LOCK = HERE/"locked.json"
TRACKS = ("joint","iou")


def write(file,rows):
    with (HERE/file).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create(stage,modes=MODES):
    assert stage in ("tune","review","test")
    split = "test" if stage=="test" else "val"
    ids = np.arange(2874) if split=="test" else read(BASE/"protocol.json")[stage]
    state = original()
    assert state==read(BANK/(split+".json"))["hashes"]==read(BANK/"trained.json")["hashes"]
    votes = {mode:predict(split,ids,mode) for mode in modes}
    patches = {mode:gpu(array(split,mode+"_idx")[ids]).long() for mode in modes}
    inverse = gpu(array(split,"inverse")[ids]).long()
    old = Study(stage,after_fusion=True)
    assert torch.equal(inverse,old.inverse)
    cfg = read(PREV/"selection.json")["settings"]
    terms = old.terms("shape")
    prob = {t:adjust(old.p,terms,**cfg[t]) for t in TRACKS}
    if stage!="tune":
        with np.load(PREV/"cache"/f"fused_{stage}_labels.npz") as z:
            for t in TRACKS:
                assert np.array_equal(prob[t].argmax(-1).cpu().numpy(),z["shape_"+t])
    return old,prob,patches,votes


def field(idx,prob,inverse):
    """Map patch distributions and average support back to all sampled copies."""
    b,n = inverse.shape
    assert (idx.flatten(1).sort(1).values.diff(dim=1)>0).all()
    assert torch.allclose(prob.sum(-1),torch.ones_like(prob[...,0]),atol=1e-5)
    slot = idx.flatten(1)
    lookup = torch.full((b,n),-1,device=idx.device,dtype=torch.long)
    lookup.scatter_(1,slot,torch.arange(slot.size(1),device=idx.device)[None].expand_as(slot))
    at = lookup.gather(1,inverse)
    inside = at>=0
    q = prob.flatten(1,2).gather(1,at.clamp_min(0)[...,None].expand(-1,-1,6))
    mean = prob.mean(2).gather(1,(at.clamp_min(0)//idx.size(2))[...,None].expand(-1,-1,6))
    return q,mean,inside


def evidence(base,fields):
    q,mean,inside = fields
    conf,winner = q.max(-1)
    support = mean.gather(2,winner[...,None]).squeeze(2)
    peak = base.amax(1).gather(1,winner)
    # Reliable independent votes can overcome even a very weak prior.
    trust = conf.square()*(.55+.45*support)
    rescue = torch.sigmoid((.60-peak)/.08)*trust
    return dict(q=q,mask=inside,trust=trust,rescue=rescue)


def fuse(base,signals,weight,boost,flat=False):
    strength = weight if flat else signals["trust"]*weight
    w = (strength+boost*signals["rescue"]).clamp(max=.95)*signals["mask"]
    return (1-w[...,None])*base+w[...,None]*signals["q"]


def coverage(ev,old,prob,fields):
    """GT is used only after mask construction. Coverage never selects a region."""
    old_hit = torch.zeros_like(old.p,dtype=torch.bool)
    old_hit[old.i[:,None],old.idx,old.j[:,None]] = True
    old_hit = old_hit.gather(1,old.inverse[...,None].expand(-1,-1,6))
    target_hit = old_hit.gather(2,gpu(ev.y).long()[...,None]).squeeze(2).cpu().numpy()
    masks = {"old_per_part":target_hit,"old_union":old_hit.any(2).cpu().numpy()}
    for mode,(_,_,mask) in fields.items():
        masks[mode] = mask.cpu().numpy()
    masks["old_plus_geometry"] = masks["geometry"]|target_hit
    rows = []
    for track,base in prob.items():
        pred = base.argmax(-1).cpu().numpy()
        iou,_,found,_ = compute(ev.y,pred,ev.legal)
        for method,mask in masks.items():
            hits = ev.count(np.where(mask,ev.y,0))
            hits[:,0] -= (~mask).sum(1)
            miss = ev.small&(found==0)
            zero = ev.small&(iou==0)
            intersect = hits>0
            rows.append(dict(track=track,method=method,mean_sample_points=float(mask.sum(1).mean()),
                             small=int(ev.small.sum()),covered=int((intersect&ev.small).sum()),
                             covered_half=int(((hits*2>=ev.gt)&ev.small).sum()),
                             small_point_pct=100*hits[ev.small].sum()/ev.gt[ev.small].sum(),
                             missed=int(miss.sum()),missed_covered=int((intersect&miss).sum()),
                             zero=int(zero.sum()),zero_covered=int((intersect&zero).sum())))
            if method=="old_per_part":
                prior_intersection = intersect
            rows[-1]["missed_incremental"] = int((miss&intersect&~prior_intersection).sum())
    return rows


@torch.no_grad()
def tune():
    setup()
    if LOCK.exists():
        raise FileExistsError("Use run_geo.py with the existing selection.")
    old,prob,patches,votes = create("tune")
    ev = old.ev
    fields = {k:field(patches[k],votes[k],old.inverse) for k in MODES}
    write("tune_coverage.csv",coverage(ev,old,prob,fields))
    rows,chosen,controls = [],{},{}
    for track,base in prob.items():
        ref = metrics(ev,base.argmax(-1).cpu().numpy())
        controls[track] = ref
        signals = evidence(base,fields["geometry"])
        sweep = []
        for w in (0.,.15,.3,.45,.55,.65,.75):
            for b in (0.,.25,.5,.75,1.,1.5):
                pred = fuse(base,signals,w,b).argmax(-1).cpu().numpy()
                result = metrics(ev,pred)
                eligible = (result["missed"]<ref["missed"] and result["zero_hit"]<=ref["zero_hit"]
                            and result["small"]>=ref["small"] and result["instance"]>ref["instance"])
                row = dict(track=track,weight=w,boost=b,**result,eligible=eligible)
                sweep.append(row)
                rows.append(row)
        active = [r for r in sweep if r["weight"] or r["boost"]]
        success = [r for r in active if r["eligible"]]
        fallback = [r for r in active if r["missed"]<=ref["missed"] and r["zero_hit"]<=ref["zero_hit"]]
        def best(pool):
            return max(pool,key=lambda r:(r["instance"],r["small"],-r["missed"]))
        chosen[track] = dict(primary=best(success or fallback or active),iou=best(active),
                             recall=min(active,key=lambda r:(r["zero_hit"],r["missed"],-r["instance"])))
        print(track,ref,chosen[track],flush=True)
    write("tune.csv",rows)
    dump(LOCK,dict(original=original(),training=read(BANK/"trained.json"),choices=chosen,controls=controls))


if __name__=="__main__":
    tune()
