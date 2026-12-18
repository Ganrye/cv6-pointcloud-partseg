"""XYZ region-local decisions. No fitting and no edits to upstream artifacts."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
GEO = OUT.parent/"xyz_geo_proposals_20261217"
sys.path.insert(0,str(GEO))
from geometry import BANK,BASE,DATA,read,original,sha,setup,dump,data
from study_geo import LOCK,TRACKS,create,field,evidence,fuse,metrics
from consensus import restrict

CACHE = OUT/"cache"
CACHE.mkdir(exist_ok=True)
PLAN = OUT/"selection.json"


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fingerprint():
    saved = read(GEO/"verified.json")
    assert original()==saved["original"]
    assert sha(LOCK)==saved["lock_sha256"]
    assert read(LOCK)["training"]==read(BANK/"trained.json")
    assert all(sha(BANK/key)==digest for key,digest in saved["new"].items())
    return {k:saved[k] for k in ("original","new","lock_sha256")}


def regions(idx,inverse):
    # A source point belongs to at most one patch. Repeated samples share its ID.
    n,r,k = idx.shape
    assert (idx.flatten(1).sort(1).values.diff(dim=1)>0).all()
    index = torch.full_like(inverse,r)
    index.scatter_(1,idx.flatten(1),torch.arange(r,device=idx.device).repeat_interleave(k).expand(n,-1))
    return index.gather(1,inverse)


class Local:
    def __init__(self,base,proposal,votes,region):
        self.before = before = base.argmax(-1)
        self.proposal = proposal
        self.region = region
        self.votes = votes
        n,r,k,d = votes.shape
        self.r = r
        self.whole = torch.zeros_like(votes[:,0,0],dtype=torch.bool).scatter_(1,before,True)
        # Max over the old probabilities of points in this patch, across copies.
        peak = base.new_zeros(n,r+1,d)
        peak.scatter_reduce_(1,region[...,None].expand_as(base),base,"amax")
        self.peak = peak[:,:r]
        present = torch.zeros_like(peak,dtype=torch.bool)
        present.flatten(1).scatter_(1,region*d+before,True)
        self.present = present[:,:r]
        self.support = (votes>=.80).sum(2)
        self.lookup = region*d+proposal
        self.inside = region<r
        assert torch.all(self.inside|(before==proposal))

    def apply(self,allowed):
        # One extra row encodes points outside the geometry proposals.
        ok = torch.cat((allowed,torch.zeros_like(allowed[:,:1])),1)
        return torch.where(ok.flatten(1).gather(1,self.lookup),self.proposal,self.before)

    def decide(self,minimum=4,relaxed=4,threshold=1.,floor=0.,scope="new"):
        # "new" changes only admission for labels missing from the old object.
        # "all" treats even a label elsewhere in the object as new in this patch.
        known = self.whole[:,None,:] if scope=="new" else self.present
        needed = torch.where(self.peak>=threshold,relaxed,minimum)
        return self.apply(known | ((self.support>=needed)&(self.peak>=floor)))

    def controls(self):
        return dict(shape=self.before,direct=self.proposal,
                    whole4=restrict(self.before,self.proposal,self.votes,4),
                    whole6=restrict(self.before,self.proposal,self.votes,6),
                    closed=restrict(self.before,self.proposal,self.votes,9),
                    local4=self.decide(),local6=self.decide(6,6),
                    local_all=self.decide(scope="all"),
                    corroborated=self.decide(6,2,.20,.05))


def cpu(p):
    return p.cpu().numpy().astype(np.uint8)


def prepare(stage):
    old,prob,patches,votes = create(stage,("geometry",))
    idx,raw = patches["geometry"],votes["geometry"]
    points = field(idx,raw,old.inverse)
    region = regions(idx,old.inverse)
    assert torch.equal(region<raw.size(1),points[-1])
    rules = {}
    with np.load(BANK/(stage+"_consensus.npz")) as prev:
        for track in TRACKS:
            cfg = read(LOCK)["choices"][track]["primary"]
            base = prob[track]
            proposal = fuse(base,evidence(base,points),cfg["weight"],cfg["boost"]).argmax(-1)
            rule = Local(base,proposal,raw,region)
            rule.baselines = {k:cpu(p) for k,p in rule.controls().items()}
            for key,tag in zip(("shape","direct","whole4","whole6","closed"),
                               ("shape","geometry","half","strict","closed")):
                assert np.array_equal(rule.baselines[key],prev[tag+"_"+track])
            rules[track] = rule
    return old.ev,rules


@torch.no_grad()
def tune():
    if PLAN.exists():
        raise FileExistsError("Selection already frozen")
    setup()
    state = fingerprint()
    ev,rules = prepare("tune")
    rows,anchors,choices = [],[],{}
    for track,rule in rules.items():
        for name,p in rule.baselines.items():
            anchors.append(dict(track=track,method=name,**metrics(ev,p)))
        ref = metrics(ev,rule.baselines["whole4"])
        sweep = []
        # Require stronger local agreement when baseline evidence is weak.
        for minimum in (4,6,8):
            for relaxed in (1,2,3):
                for threshold in (.1,.2,.3,.4):
                    for floor in (0.,.05):
                        cfg = dict(minimum=minimum,relaxed=relaxed,threshold=threshold,floor=floor)
                        score = metrics(ev,cpu(rule.decide(**cfg)))
                        eligible = (score["instance"]>=ref["instance"] and score["small"]>=ref["small"]
                                    and all(score[k]<=ref[k] for k in ("missed","absent_fp","zero_hit")))
                        row = dict(track=track,**cfg,**score,eligible=eligible)
                        sweep.append(row)
        rows.extend(sweep)
        # Use the same rule in both tracks. Prefer fewer missed/false parts,
        # then higher instance IoU. Zero-hit counts guard against empty recoveries.
    groups = list(zip(rows[:len(rows)//2],rows[len(rows)//2:]))
    good = [g for g in groups if all(x["eligible"] for x in g)]
    def rank(group):
        return (sum(x["missed"]+x["absent_fp"] for x in group),sum(x["zero_hit"] for x in group),
                -sum(x["instance"] for x in group),-sum(x["small"] for x in group),
                -group[0]["minimum"],-group[0]["threshold"],-group[0]["floor"])
    if good:
        record = min(good,key=rank)[0]
        choices = {k:record[k] for k in ("minimum","relaxed","threshold","floor")}
    else:
        choices = dict(minimum=4,relaxed=4,threshold=1.,floor=0.)
    write("tune.csv",anchors)
    write("grid.csv",rows)
    assert fingerprint()==state
    dump(PLAN,dict(hashes=state,eligible_pairs=len(good),config=choices,
                   grid_hash=sha(OUT/"grid.csv"),source=sha(OUT/"admission.py")))
    print("eligible pairs",len(good),"selected",choices,flush=True)


if __name__=="__main__":
    tune()
