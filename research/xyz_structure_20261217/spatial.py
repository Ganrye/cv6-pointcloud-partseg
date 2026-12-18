"""Local semantic scores and connected components modify the fused XYZ field."""
from inputs import CACHE,SOFT,BASE,load,read,gpu,check
from fit import features,predict
import torch
import numpy as np


def correction_terms(prob,existence,raw,q,s,objects,parts,index,inverse):
    # Map the one prediction per distinct source point back to every sampled copy.
    row = torch.zeros(len(q),prob.size(1),device=prob.device)
    logit_change = (torch.logit(q,eps=.001)-torch.logit(raw,eps=.001)).clamp(-3,3)
    # When the original probability is tiny, reduce the effect of an unstable ratio.
    row.scatter_(1,index,logit_change*raw.div(.05).clamp(max=1))
    residual = torch.zeros_like(prob)
    residual[objects,:,parts] = row.gather(1,inverse[objects])
    confidence = (existence[objects,parts]+s)*.5
    risk = torch.zeros_like(existence)
    risk[objects,parts] = (1-confidence).square()
    rescue = torch.zeros_like(existence)
    peak = prob.amax(1)[objects,parts]
    rescue[objects,parts] = torch.sigmoid((.58-peak)/.08)*s
    return residual,risk[:,None],rescue[:,None]


def adjust(p,terms,strength,penalty,boost):
    local,risk,rescue = terms
    score = p*torch.exp(strength*local + (boost*rescue-penalty*risk))
    return score/score.sum(2,True).clamp_min(1e-12)


class Study:
    def __init__(self,stage,after_fusion=False):
        self.stage = stage
        self.ev,self.p,_,self.prev = load(stage)
        split = "test" if stage=="test" else "val"
        ids = np.arange(2874) if stage=="test" else read(BASE/"protocol.json")[stage]
        if after_fusion:
            from regions import extract
            from build import data
            x,src = data(split,"x")[ids],data(split,"src")[ids]
            chunks = []
            for start in range(0,len(ids),24):
                sl = slice(start,start+24)
                chunks.append(extract(gpu(x[sl]),self.p[sl],gpu(src[sl]).long()))
            packed = {k:torch.cat([item[k] for item in chunks]) for k in chunks[0]}
            obj,point,lab,i,j,fields = features(split,packed,ids)
            ids = np.arange(len(ids))
        else:
            obj,point,lab,i,j,fields = features(split)
        lookup = torch.full((len(fields["index"]),),-1,device=i.device,dtype=torch.long)
        lookup[gpu(np.asarray(ids)).long()] = torch.arange(len(ids),device=i.device)
        use = lookup[i]>=0
        orig = i[use]
        self.i = lookup[orig]
        self.j = j[use]
        self.obj,self.point,self.lab = obj[use],point[use],lab[use]
        self.idx = fields["index"][orig,self.j]
        self.inverse = fields["inverse"][ids]
        assert torch.equal(fields["inverse"][orig].gather(1,fields["original"][orig,self.j]),self.idx)
        if stage!="tune":
            with np.load(SOFT/"cache"/(stage+".npz")) as z:
                for name in self.prev:
                    assert np.array_equal(z[name],self.prev[name])
                for name in ("balanced","frequency","frequency_iou","recall"):
                    self.prev[name] = z[name]

    def terms(self,variant):
        s,q = predict(variant,self.obj,self.point,self.lab)
        return correction_terms(self.p,self.ev.exists,self.point[...,0],q,s,self.i,self.j,self.idx,self.inverse)

    def decide(self,terms,cfg):
        z = adjust(self.p,terms,**cfg)
        assert torch.isfinite(z).all() and torch.allclose(z.sum(2),torch.ones_like(z[...,0]),atol=1e-5)
        return z.argmax(-1).cpu().numpy()
