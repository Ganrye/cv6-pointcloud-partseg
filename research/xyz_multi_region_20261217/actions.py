"""Create mutually exclusive region proposals and exact training targets."""
import sys
import numpy as np
import torch
from propose_labels import (CACHE,MODEL,read,sha,info,data,array,audit,gpu,TRACKS,
                            dataset,setup,dump)
from gain_data import gain,descriptors

OPTIONS = ("legacy","pointwise","rank1","rank2","rank3")


def unpack(values,slots):
    # Slots 0..255 are unique sources. Slot 256 denotes an untouched point.
    v = values.flatten(1,2)
    v = torch.cat((v,torch.zeros_like(v[:,:1])),1)
    row = torch.arange(len(slots),device=slots.device)[:,None]
    return v[row,slots]


def alternatives(out,slots,k,before,legacy):
    """Generate class-focused masks without any ground truth or vote thresholds."""
    inside = slots<256
    point = torch.where(inside,unpack(out.argmax(-1),slots),before)
    # Rank according to strong local evidence as well as mean patch support.
    salience = .7*out.amax(2)+.3*out.mean(2)
    legal = torch.arange(6,device=k.device)[None,None,:]<k[:,None,None]
    ranked = salience.masked_fill(~legal,-1).argsort(dim=-1,descending=True,stable=True)
    yield legacy
    yield point
    for rank in range(3):
        label = ranked[:,:,rank:rank+1].expand(-1,-1,8)
        support = out.gather(-1,label[...,None]).squeeze(-1)
        # Keep the strongest subregion for each hypothesis, including a weak
        # runner-up even when it never wins an argmax. All other labels stay put.
        peak = support.amax(2,keepdim=True)
        mask = (support>=.6*peak)&(peak>0)&(k[:,None,None]>rank)
        yield torch.where(inside&unpack(mask,slots),unpack(label,slots),before)


def load_fields(stage):
    path = CACHE/(stage+"_proposal.npz")
    meta = read(CACHE/(stage+"_proposal.json"))
    assert sha(path)==meta["sha"] and sha(MODEL)==meta["model"]
    with np.load(path) as z:
        fields = {k:z[k] for k in z.files}
    with dataset(stage) as z:
        region = z["region"]
        assert np.array_equal(fields["slots"]//8,region)
        for t in TRACKS:
            for key in ("shape","geometry"):
                fields[t+key] = z[t+"_"+key]
    return fields


@torch.no_grad()
def build(stage):
    setup()
    if (CACHE/(stage+"_actions.json")).exists():
        raise FileExistsError(stage)
    assert audit()==read(MODEL)["prior"]
    split,ids,c,off,k = info(stage)
    fields = load_fields(stage)
    train = stage=="train"
    if train:
        y = data("train","y")-off[:,None]
    saved = {}
    def keep(key,a):
        saved.setdefault(key,[]).append(a.cpu().numpy())
    rng = torch.Generator(device="cuda").manual_seed(911)
    for start in range(0,len(ids),128):
        sl = slice(start,min(start+128,len(ids)))
        def get(name):
            return gpu(fields[name][sl])
        slots = get("slots").long()
        reg = slots//8
        geo = gpu(array(split,"geometry_feat")[ids[sl]]).float()
        num = gpu(k[sl]).long()
        out = get("out")
        exists = get("exist")
        prior,old,new = [unpack(v,slots) for v in (get("p"),get("q"),out)]
        if train:
            truth = gpu(y[sl]).long()
        for t in TRACKS:
            before,legacy = get(t+"shape").long(),get(t+"geometry").long()
            # Only region statistics use the padded background. Fill the
            # off-patch probabilities with the corresponding frozen labels.
            p = torch.where((slots<256)[...,None],prior,torch.nn.functional.one_hot(before,6).float())
            candidates = [before]
            for i,d in enumerate(alternatives(out,slots,num,before,legacy),1):
                assert torch.all((d<num[:,None])&((d==before)|(slots<256)))
                # If two alternatives induce exactly the same change, score it once.
                unique = torch.ones(len(out),33,dtype=torch.bool,device="cuda")
                for prev in candidates:
                    diff = torch.zeros_like(unique,dtype=torch.long).scatter_add_(1,reg,(d!=prev).long())
                    unique &= diff>0
                candidates.append(d)
                prob = new.gather(2,d[...,None]).squeeze(-1)*(d!=before)
                peak = prob.new_zeros(len(out),33).scatter_reduce_(1,reg,prob,"amax")
                if train and i>=3:
                    # Downsample very weak negatives by model score only (no GT).
                    unique &= (peak>=.005)|(torch.rand(peak.shape,device="cuda",generator=rng)<1/32)
                action = torch.where(unique.gather(1,reg),d,before)
                x,b,r,j = descriptors(before,action,reg,p,old,new,geo,exists,num,t,"full")
                if not len(r):
                    continue
                extra = torch.cat((torch.nn.functional.one_hot(torch.full_like(r,i-1),5).float(),
                                   peak[r,j,None],peak[r,j,None].clamp_min(1e-8).log()),1)
                keep(t+"_x",torch.cat([x,extra],1))
                keep(t+"_bound",b)
                keep(t+"_index",torch.stack([r+start,j,torch.full_like(j,i)],1).int())
                if train:
                    target = gain(before,action,reg,truth,num)[r,j]
                    assert (target.abs()<=b+1.e-6).all()
                    keep(t+"_gain",target)
            if not train:
                keep(t+"_options",torch.stack(candidates,1).byte())
        if not train:
            keep("region",reg.byte())
        if start%2560==0:
            print(stage,start,flush=True)
    arrays = {key:np.concatenate(v) for key,v in saved.items()}
    summary = {}
    for t in TRACKS:
        assert np.isfinite(arrays[t+"_x"]).all()
        summary[t] = np.bincount(arrays[t+"_index"][:,2],minlength=6).tolist()
    path = CACHE/(stage+"_actions.npz")
    np.savez(path,**arrays)
    dump(CACHE/(stage+"_actions.json"),dict(sha=sha(path),counts=summary,source=sha(MODEL)))
    print(stage,summary,flush=True)


if __name__=="__main__":
    build(sys.argv[1])
