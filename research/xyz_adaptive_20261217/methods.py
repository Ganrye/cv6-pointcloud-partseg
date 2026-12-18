"""All postprocessing functions take only XYZ predictions and retrieval evidence."""
from build import OLD, CACHE, read, gpu
from evaluate import Evaluation
from presence import infer
import numpy as np
import torch


def pool_size(sim,gap):
    rank = torch.arange(sim.size(1),device=sim.device)[None]
    return ((sim>=sim[:,:1]-gap)|(rank<3)).sum(1)


def retrieve(scores,labels,sim,spec):
    gap,temp,beta = spec
    logits = scores.float()*temp
    if beta:
        logits += beta*(sim-sim[:,:1])[...,None]
    if gap:
        limit = pool_size(sim,gap)
        rank = torch.arange(sim.size(1),device=sim.device)[None]
        logits.masked_fill_((rank>=limit[:,None])[...,None],-torch.inf)
    weights = logits.softmax(1)
    votes = weights.new_zeros(len(weights),weights.shape[2],6)
    return votes.scatter_add_(2,labels.long().transpose(1,2),weights.transpose(1,2))


def suppress(prob,exists,threshold):
    if not threshold:
        return prob
    # Always preserve the most prevalent predicted part of the object.
    keep = (exists>=threshold).scatter(1,prob.sum(1).argmax(1,keepdim=True),True)
    masked = prob*keep[:,None]
    return torch.where(masked.sum(2,True)>0,masked,prob)


class Experiment(Evaluation):
    def __init__(self,split,indices):
        super().__init__(split,indices)
        del self.random
        self.group = gpu(np.array(read(OLD/"lock.json")["grouped"],dtype="f")[self.c])[:,None,None]
        self.exists = infer(split)[indices]
        with np.load(CACHE/(split+".npz")) as z:
            self.sim,self.scores,self.labels = [gpu(z[k][indices]) for k in ("sim","scores","labels")]
        with np.load(CACHE/(split+"_mirror.npz")) as z:
            self.patch,self.weights = [gpu(z[k][indices]) for k in ("idx","w")]

    def distribution(self,spec):
        if spec is None:
            return self.v
        return torch.cat([retrieve(self.scores[i:i+128],self.labels[i:i+128],self.sim[i:i+128],spec)
                          for i in range(0,self.n,128)])

    def combine(self,v,scale):
        w = (self.group*scale).clamp(max=.65)
        return (1-w)*self.p+w*v

    def reflect(self,p,mode):
        if mode=="old":
            return p+self.alpha*(p[self.row,self.pair]-p)
        if mode=="off":
            return p
        if mode=="mutual":
            back = self.pair[self.row,self.pair]
            consistent = back==torch.arange(2048,device=p.device)[None]
            a = self.alpha*torch.where(consistent[...,None],1.,.35)
            return p+a*(p[self.row,self.pair]-p)
        a = self.alpha
        # Slice by object to bound memory on an 8 GB GPU.
        out = []
        for i in range(0,self.n,128):
            sl = slice(i,i+128)
            w = self.weights[sl].float()
            z = w.sum(2,True)
            patch = p[self.row[sl,:,None],self.patch[sl].long()]
            avg = (patch*w[...,None]).sum(2)/z.clamp_min(1e-8)
            avg = torch.where(z>0,avg,p[sl])
            if mode=="hybrid":
                avg = (avg+p[self.row[sl],self.pair[sl]])*.5
            elif mode=="confidence":
                # Attenuate a patch less certain than the query.
                ratio = (avg.amax(-1,True)/p[sl].amax(-1,True).clamp_min(1e-6)).clamp(max=1)
                avg = p[sl]+ratio*(avg-p[sl])
            elif mode!="patch":
                raise ValueError(mode)
            out.append(p[sl]+a[sl]*(avg-p[sl]))
        return torch.cat(out)

    def final(self,p,threshold):
        return suppress(p,self.exists,threshold).argmax(-1).cpu().numpy()

    def predict_config(self,cfg):
        v = self.distribution(cfg["retrieval"])
        return self.final(self.reflect(self.combine(v,cfg["scale"]),cfg["mirror"]),cfg["threshold"])
