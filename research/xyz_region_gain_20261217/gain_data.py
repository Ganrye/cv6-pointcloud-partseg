"""Region features contain no GT. Calculate GT gains in a separate function."""
import sys,time
import torch
import numpy as np
from train_input import CACHE,SPATIAL,PREV,ROOT,INPUT,read,sha,BASE,DATA,setup,dump,data,gpu,fingerprint,TRACKS
from admission import regions
from geometry import BANK
from study_geo import field,evidence,fuse,create,LOCK
from train_geo import predict as patch_predict,array
from regions import extract
from fit import features,predict
from spatial import correction_terms,adjust
from presence import infer

MODES = ("full","novel")


def tally(labels,weights=None):
    v = torch.ones_like(labels,dtype=torch.float) if weights is None else weights.float()
    return v.new_zeros(len(labels),6).scatter_add_(1,labels,v)


def grouped(region,label,w):
    index = region*6+label
    z = w.float().new_zeros(len(w),33*6).scatter_add_(1,index,w.float())
    return z.view(len(w),33,6)[:,:32]


def gain(before,direct,region,y,k):
    """(Object mIoU after one patch) - (original object mIoU), in fractions."""
    def iou(tp,union):
        return torch.where(union>0,tp.double()/union.clamp_min(1),1.)
    gt = tally(y)
    n = tally(before)
    hit = tally(before,before==y)
    changed = direct!=before
    diff = grouped(region,direct,changed)-grouped(region,before,changed)
    hitdiff = grouped(region,y,((direct==y).float()-(before==y).float()))
    tp = hit[:,None]+hitdiff
    part_delta = iou(tp,(gt+n)[:,None]+diff-tp)-iou(hit,gt+n-hit)[:,None]
    return (part_delta.sum(-1)/k[:,None]).float()


def descriptors(before,direct,region,base,q,posterior,geo,exists,k,track,mode):
    """Aggregate transition statistics, patch geometry and model evidence."""
    change = direct!=before
    add = grouped(region,direct,change)
    drop = grouped(region,before,change)
    count = tally(before)
    r,j = (add.sum(-1)>0).nonzero(as_tuple=True)
    plus,minus = add[r,j],drop[r,j]
    n = plus.sum(1)
    dst,src = plus.argmax(1),minus.argmax(1)
    old = count[r]
    # Label-free bound on the absolute IoU change. Include absent-label jumps.
    bound = (((plus+minus)/old.clamp_min(1)).clamp(max=1).sum(1)/k[r]).clamp_min(1e-6)
    stats = [n.log1p(),bound.log(),(plus>0).sum(1).float(),(minus>0).sum(1).float(),
             (plus*(old==0)).sum(1)/n,((old>0)&(minus==old)).sum(1).float(),
             torch.full_like(n,float(track=="iou")),torch.full_like(n,float(mode=="novel"))]
    def pool(v):
        out = v.new_zeros(len(v),33)
        return out.scatter_add_(1,region,v*change)[r,j]/n
    for x in (base,q,posterior):
        a = x.gather(2,before[...,None]).squeeze(-1)
        b = x.gather(2,direct[...,None]).squeeze(-1)
        stats.extend([pool(a),pool(b),pool(b-a),pool((b-a).abs()),pool((b-a).square()),
                      pool(x.amax(-1)),pool(-(x*x.clamp_min(1e-9).log()).sum(2))])
    block = geo[r,j]
    # Some batches have no novel changes. Keep a zero-row feature matrix
    # without asking PyTorch for the sample deviation of an empty tensor.
    def spread(v):
        return v.std(1) if len(v) else v.sum(1)
    stats.extend([block[:,:,63].mean(1),block[:,:,63].amax(1),spread(block[:,:,63])])
    for dim in (22,23,25,38,39,41,54,55,57,58,59):
        stats.append(block[:,:,dim].mean(1))
    occ = grouped(region,before,torch.ones_like(change))
    total = occ.sum(-1).clamp_min(1)
    stats.append(total[r,j].log())
    patch_idx = region[...,None].expand_as(base)
    def local(x):
        summed = x.new_zeros(len(x),33,6).scatter_add_(1,patch_idx,x)
        peak = x.new_zeros(len(x),33,6).scatter_reduce_(1,patch_idx,x,"amax")
        return summed[:,:32]/total[...,None],peak[:,:32]
    # q is undefined beyond the proposals. Exclude those entries everywhere.
    qmask = q*(region<32)[...,None]
    for x in (base,qmask,posterior):
        avg,peak = local(x)
        mass = x.sum(1)
        maximum = x.amax(1)
        for label in (src,dst):
            stats.extend([avg[r,j,label],peak[r,j,label],mass[r,label].log1p(),maximum[r,label]])
    for label in (src,dst):
        stats.extend([exists[r,label],old[torch.arange(len(r),device=r.device),label].log1p(),
                      occ[r,j,label]/total[r,j],add[r,j,label]/n,drop[r,j,label]/n,
                      add.sum(1)[r,label].log1p(),drop.sum(1)[r,label].log1p()])
    x = torch.cat([torch.stack(stats,1),block[:,:,:6].mean(1),spread(block[:,:,:3])],1)
    assert torch.isfinite(x).all()
    return x,bound,r,j


def spatial_train(p,exists,sl):
    ids = np.arange(sl.start,sl.stop)
    items = []
    for u in range(sl.start,sl.stop,24):
        sub = slice(u,min(u+24,sl.stop))
        a = u-sl.start
        items.append(extract(gpu(data("train","x")[sub]),p[a:a+24],gpu(data("train","src")[sub]).long()))
    fields = {key:torch.cat([item[key] for item in items]) for key in items[0]}
    obj,point,lab,i,j,lookup = features("train",fields,ids)
    s,q = predict("shape",obj,point,lab)
    terms = correction_terms(p,exists,point[...,0],q,s,i,j,lookup["index"][i,j],lookup["inverse"])
    cfg = read(SPATIAL/"selection.json")["settings"]
    return {t:adjust(p,terms,**cfg[t]) for t in TRACKS},lookup["inverse"]


def batches(stage):
    if stage=="train":
        m = read(CACHE/"input.json")
        assert m["hashes"]==fingerprint() and m["sha"]==sha(INPUT)
        probs = np.load(INPUT,mmap_mode="r")
        exists = infer("train")
        for start in range(0,len(probs),768):
            stop = min(start+768,len(probs))
            all_raw = patch_predict("train",np.arange(start,stop),"geometry")
            for u in range(start,stop,192):
                sl = slice(u,min(u+192,stop))
                base,inv = spatial_train(gpu(probs[sl]),exists[sl],sl)
                assert torch.equal(inv,gpu(array("train","inverse")[sl]).long())
                yield sl,base,exists[sl],gpu(array("train","geometry_idx")[sl]).long(),inv,all_raw[u-start:u-start+192]
            print("train",stop,flush=True)
    else:
        old,prob,patches,raw = create(stage,("geometry",))
        for u in range(0,len(old.inverse),192):
            sl = slice(u,min(u+192,len(old.inverse)))
            yield sl,{t:p[sl] for t,p in prob.items()},old.ev.exists[sl],patches["geometry"][sl],old.inverse[sl],raw["geometry"][sl]


@torch.no_grad()
def main(stage):
    setup()
    state = fingerprint()
    assert stage in ("train","tune","review","test")
    if (CACHE/(stage+".json")).exists():
        raise FileExistsError(stage)
    split = {"tune":"val","review":"val"}.get(stage,stage)
    ids = np.array(read(BASE/"protocol.json")[stage]) if split=="val" else np.arange(len(data(split,"c")))
    c = data(split,"c")[ids]
    parts = read(DATA/split/"objects.json")["parts"]
    off = np.array([a[0] for a in parts])[c]
    k = np.array([len(a) for a in parts])[c]
    y = data(split,"y")[ids]-off[:,None]
    choices = read(LOCK)["choices"]
    store = {}
    def keep(name,a):
        store.setdefault(name,[]).append(a.cpu().numpy())
    previous = {}
    if stage!="train":
        with np.load(BANK/(stage+"_consensus.npz")) as z:
            previous = {name:z[name] for name in z.files}
    for sl,probs,exist,idx,inv,raw in batches(stage):
        region = regions(idx,inv)
        vote = field(idx,raw,inv)
        geo = gpu(array(split,"geometry_feat")[ids[sl]]).float()
        keep("region",region.byte())
        for track in TRACKS:
            base = probs[track]
            cfg = choices[track]["primary"]
            posterior = fuse(base,evidence(base,vote),cfg["weight"],cfg["boost"])
            shape,direct = base.argmax(-1),posterior.argmax(-1)
            closed = torch.where(tally(shape).gather(1,direct)>0,direct,shape)
            assert ((shape==direct)|(region<32)).all()
            for tag,z in (("shape",shape),("geometry",direct),("closed",closed)):
                if stage!="train":
                    assert np.array_equal(previous[tag+"_"+track][sl],z.cpu().numpy())
                keep(track+"_"+tag,z.byte())
            for mode,before in zip(MODES,(shape,closed)):
                x,scale,r,j = descriptors(before,direct,region,base,vote[0],posterior,geo,exist,gpu(k[sl]),track,mode)
                prefix = track+"_"+mode+"_"
                for key,val in (("x",x),("scale",scale),("row",r+sl.start),("patch",j)):
                    keep(prefix+key,val)
                if stage=="train":
                    keep(prefix+"gain",gain(before,direct,region,gpu(y[sl]).long(),gpu(k[sl]))[r,j])
    values = {key:np.concatenate(seq) for key,seq in store.items()}
    path = CACHE/(stage+".npz")
    np.savez(path,**values)
    summary = {key:len(v) for key,v in values.items() if key.endswith("_x")}
    assert state==fingerprint()
    dump(CACHE/(stage+".json"),dict(hashes=state,rows=summary,sha=sha(path)))
    print(stage,summary,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
