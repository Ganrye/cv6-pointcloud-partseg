"""Paired forward time on real XYZ samples. Reference IDs and bank features already resident."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from sources import ROOT,OLD,W,OUT,RET,DATA,BANK,SEEDS,read,write,ids,gpu,data,dump
from ablate import CONFIG,plancheck,spatial,geo_finish
from extra import EXTRA
from xyz_gate import features,mix,network,load_networks
from verify import acceptance_features,context_features,margin
from compare import load_gate
from geometry import propose
from prepare import mirror,embed
from methods import retrieve
from mirror import patch
from presence import head,PATH
from fit import Region,normalize
from train_geo import PatchModel,WEIGHTS
from regions import extract
from spatial import correction_terms
from study_geo import field
import vision

CASES=["full","no_presence_net","shared_shape","no_twenty_five","shared_vote_shape","four_shape","four_only"]


def model(net,state):
    net.load_state_dict(state)
    return net.cuda().eval()


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


class Runner:
    def __init__(self):
        vision.init()
        self.vision={}
        for i in range(16):
            mu,sd,states,k=load(W/f"visual_{i}.pt")
            self.vision[i]=(mu.cuda(),sd.cuda(),[model(vision.head(k),s) for s in states],k)
        self.nets=[model(network(),load(W/f"four_{s}.pt")) for s in SEEDS]
        self.m=load_networks(False)[0].frozen
        assert self.m.net.conv1.in_channels==3
        self.gate=load_gate("context_labels",493,189)
        self.patches=[model(PatchModel(),load(p)) for p in WEIGHTS]
        reg=load(ROOT.parent/"xyz_structure_20261217/cache/shape.pt")
        self.scale=[x.cuda() for x in reg["stats"]]
        self.spatial=[model(Region(),st) for st in reg["states"]]
        self.w=gpu(np.array(read(RET.parent/"lock.json")["grouped"],dtype="f"))
        legal=read(DATA/"val/objects.json")["parts"]
        self.lookup=gpu(np.array([l+[-1]*(6-len(l)) for l in legal])).long()
        self.ready=load(PATH)
        self.pres=[model(head(67),st) for st in self.ready["states"]]
        self.mu=self.ready["mu"].cuda()
        self.sd=self.ready["sd"].cuda()
        self.counts=gpu(np.load(PATH.parent/"train.npz")["counts"]).float()
        self.capture={}
        self.m.net.convs4.register_forward_pre_hook(self.save_features)

    def save_features(self,module,args):
        self.capture["f"]=args[0].transpose(1,2).half()

    def prepare(self):
        split,review=ids("review")
        c=data(split,"c")[review].reshape(-1)
        rng=np.random.default_rng(182)
        self.rows=np.concatenate([rng.choice(np.flatnonzero(c==i),3,replace=False) for i in range(16)])
        ix=review[self.rows]
        with np.load(PATH.parent/"val.npz") as z:
            ref,sim=z["ids"][ix],z["sim"][ix]
        with np.load(RET/"val.npz") as z:
            assert np.array_equal(ref[:,:5],z["near_ids"][ix])
        unique,rev=np.unique(ref,return_inverse=True)
        tx=gpu(data("train","x")[unique])
        tc=gpu(data("train","c")[unique]).long()
        ty=gpu(data("train","y")[unique]).long()-self.lookup[tc,0,None]
        train_f=[]
        for j in range(0,len(tx),16):
            self.m.net.forward_with_features(tx[j:j+16].transpose(1,2).contiguous(),F.one_hot(tc[j:j+16],16).float())
            train_f.append(self.capture["f"])
        self.tx,self.ty,self.tf=tx,ty,torch.cat(train_f)
        self.batches=[]
        for j in range(0,len(ix),8):
            sl=slice(j,j+8)
            sub=ix[sl]
            self.batches.append((gpu(data("val","x")[sub]),gpu(data("val","src")[sub]).long(),
                 gpu(c[self.rows[sl]]).long(),gpu(rev.reshape(ref.shape)[sl]).long(),gpu(sim[sl]),
                 gpu(ref[sl]).long(),np.unique(c[self.rows[sl]]).tolist()))

    def depth(self,x,c,cats):
        d,v=vision.r.predict(x)
        d=gpu(d).float()
        q=x.new_zeros(len(c),2048,6)
        for label in cats:
            mu,sd,nets,k=self.vision[label]
            use=c==label
            feat=(d[use]-mu)/sd
            q[use,:,:k]=torch.stack([m(feat).softmax(-1) for m in nets]).mean(0)
        return q,gpu(v).float()[...,None]

    def old_presence(self,p,x,ref,sim,legal):
        t=p.topk(64,dim=1).values
        count=F.one_hot(p.argmax(-1),6).sum(1).float()
        mass=p.sum(1)
        centroid=(p.transpose(1,2)@x)/mass.clamp_min(1e-6)[...,None]
        spread=(p.transpose(1,2)@x.square())/mass.clamp_min(1e-6)[...,None]-centroid.square()
        stats=[mass.log1p(),count.log1p(),t[:,0],t[:,3],t[:,15],t[:,63],
            p.square().sum(1)/mass.clamp_min(1e-6),
            *[(p>v).sum(1).float().log1p() for v in (.05,.25,.75)],*spread.unbind(-1)]
        ref_n=self.counts[ref]
        cols=[torch.stack(stats,2),F.one_hot(legal.clamp_min(0),50).float()]
        for k in (5,20):
            w=(30*sim[:,:k]).softmax(1)[...,None]
            cols.append(torch.stack([(w*(ref_n[:,:k]>0)).sum(1),(w*ref_n[:,:k].log1p()).sum(1)],-1))
        inp=((torch.cat(cols,2)-self.mu)/self.sd).clamp(-8,8)
        return torch.stack([m(inp).squeeze(-1).sigmoid() for m in self.pres]).mean(0)*(legal>=0)

    def forward(self,case,x,src,c,ref,sim,ref_id,cats):
        branch,method,end=(CONFIG|EXTRA)[case]
        frozen=self.m(x.transpose(1,2),F.one_hot(c,16).float())
        raw,first,idx,_,patchp,*_=frozen
        legal=self.lookup[c]
        def local(probs):
            return probs.gather(-1,legal[:,None].clamp_min(0).expand(-1,probs.size(1),-1)).masked_fill(legal[:,None]<0,0)
        p=local(raw)
        b=torch.zeros_like(p).scatter_(1,idx[...,None].expand(-1,-1,6),local(patchp))
        query=embed(x,self.capture["f"],True)
        scores,labs=[],[]
        adaptive=branch in ("dual","shared")
        for start in range(0,20 if adaptive else 5,5):
            near=ref[:,start:start+5]
            key=embed(self.tx[near],self.tf[near],False)
            score,match=(query[:,None]@key.transpose(-1,-2)).max(-1)
            scores.append(score)
            labs.append(self.ty[near].gather(2,match))
        vote=p.new_zeros(p.shape).scatter_add_(2,labs[0].transpose(1,2),(scores[0].float()*12).softmax(1).transpose(1,2))
        q,v=self.depth(x,c,cats)
        four=mix(*features(x,c,p,b,q,v,vote),self.nets)[0]
        if case=="four_only":
            return four.argmax(-1)
        pair,alpha=mirror(x)
        rr=torch.arange(len(x),device=x.device)[:,None]
        def sym(z):
            return z+alpha[...,None]*(z[rr,pair]-z)
        if branch=="four_sym":
            z=sym(four)
        else:
            label=patchp.argmax(-1)
            i,j=(first.gather(1,idx)!=label).nonzero(as_tuple=True)
            pos=idx[i,j]
            u,h=first[i,pos],label[i,j]
            feat=torch.cat([acceptance_features(*frozen)[i,j],F.one_hot(u,50),F.one_hot(h,50),
                            context_features(x,first,idx,label,i,pos,u,h)],1)
            take=margin(self.gate(feat))>.05
            prev=p.clone()
            prev[i[take],pos[take]]=b[i[take],pos[take]]
            other=retrieve(torch.cat(scores,1),torch.cat(labs,1),sim,(.035,50,60)) if adaptive else vote
            w=(self.w[c]*1.2).clamp(max=.65)[:,None,None]
            prev=(1-w)*prev+w*other
            if branch in ("dual","five"):
                nn,coef=patch(x,pair,alpha)
                w=coef.float()
                mass=w.sum(2,True)
                avg=(prev[rr[:,:,None],nn.long()]*w[...,None]).sum(2)/mass.clamp_min(1e-8)
                avg=(torch.where(mass>0,avg,prev)+prev[rr,pair])*.5
                prev=prev+alpha[...,None]*(avg-prev)
                z=.5*prev+.5*sym(four)
            else:
                assert branch in ("shared","simple")
                z=sym(.5*prev+.5*four)
        exists=self.old_presence(p,x,ref_id,sim,legal) if method=="both" else z.new_zeros(len(x),6)
        packed=extract(x,z,src)
        i,j=((legal>=0)&(packed["obj"][...,0]<np.log1p(256.5))).nonzero(as_tuple=True)
        obj,pt=packed["obj"][i,j],packed["point"][i,j]
        oo,xx=normalize(obj,pt,legal[i,j],self.scale)
        results=[m(oo,xx) for m in self.spatial]
        s,qq=[torch.stack(col).sigmoid().mean(0) for col in zip(*results)]
        loc,risk,boost=correction_terms(z,exists,pt[...,0],qq,s,i,j,packed["index"][i,j].long(),packed["inverse"].long())
        alt=torch.zeros_like(exists)
        alt[i,j]=(1-s).square()
        adjusted=spatial(z,method,(loc,risk,boost,alt[:,None]),exists)
        _,inv,props=propose(x,src,("geometry",))
        indices,geo=props["geometry"]
        votes=torch.stack([m(geo.half(),c,(legal>=0).sum(1)).softmax(-1) for m in self.patches]).mean(0)
        return geo_finish(adjusted,field(indices,votes,inv),votes,end)

    def timing(self):
        logs=[]
        diff={}
        for case in CASES:
            path="review_extra.npz" if case in EXTRA else "review_pred.npz"
            with np.load(OUT/path) as z:
                expected=z[case][self.rows]
            got=torch.cat([self.forward(case,*b) for b in self.batches]).cpu().numpy()
            diff[case]=int((expected!=got).sum())
            print("replay",case,diff[case],flush=True)
        rng=np.random.default_rng(42)
        for rep in range(5):
            for case in rng.permutation(CASES):
                torch.cuda.synchronize()
                start=time.perf_counter()
                for batch in self.batches:
                    self.forward(case,*batch)
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000/len(self.rows)
                logs.append(dict(case=str(case),rep=rep,ms_object=elapsed))
            print("round",rep,flush=True)
        write("timing.csv",logs)
        med={name:float(np.median([v["ms_object"] for v in logs if v["case"]==name])) for name in CASES}
        print(med,flush=True)
        dump(ROOT/"timing.json",dict(device=torch.cuda.get_device_name(),batch=8,review_rows=self.rows.tolist(),
                                    median_ms=med,replay_different_points=diff))


if __name__=="__main__":
    plancheck()
    torch.set_num_threads(4)
    with torch.no_grad():
        runner=Runner()
        runner.prepare()
        runner.timing()
