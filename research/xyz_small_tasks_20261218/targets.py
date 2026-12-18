"""Reconstruct per-action labels on CPU. No network fitting or test inputs here."""
import csv
from pathlib import Path
import sys
import torch
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/"xyz_joint_score_20261218"
sys.path.insert(0,str(PREV))
from score import check, read, sha, dump, actions, TRACKS, SEEDS, OLD
from dual import alternatives,load_fields,truth
from gain_data import grouped,tally

CACHE = ROOT/"cache"
WEIGHTS = ROOT/"weights"
for path in (CACHE, WEIGHTS):
    path.mkdir(exist_ok=True)
torch.set_num_threads(5)
NAMES = ("overall","small","recover","false_add","correct")


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prior():
    saved = read(PREV/"verified.json")
    assert check()==saved["weights"] and sha(PREV/"selection.json")==saved["selection"]
    return dict(previous=saved,verified=sha(PREV/"verified.json"))


def outcomes(before,direct,region,y,k):
    """Score one region at a time relative to the common unedited prediction."""
    gt = tally(y)
    n = tally(before)
    hit = tally(before,before==y)
    change = before!=direct
    added = grouped(region,direct,change)-grouped(region,before,change)
    fixed = grouped(region,y,(direct==y).float()-(before==y).float())
    after = n[:,None]+added
    hits = hit[:,None]+fixed
    def iou(count,tp):
        u = gt[:,None]+count-tp
        return torch.where(u>0,tp.double()/u.clamp_min(1),1.)
    delta = iou(after,hits)-iou(n[:,None],hit[:,None])
    tiny = ((gt>0)&(gt<=102))[:,None]
    overall = delta.sum(-1)/k[:,None]
    small = (delta*tiny).sum(-1)/tiny.sum(-1).clamp_min(1)
    absent = (n==0)[:,None]
    recover = (absent & tiny & (hits>0)).any(-1)
    false_add = (absent & (gt==0)[:,None] & (after>0)).any(-1)
    return torch.stack((overall,small,recover,false_add,fixed.sum(-1)>0),-1).float()


@torch.no_grad()
def build():
    if (ROOT/"labels.json").exists():
        raise FileExistsError("Use a fresh output folder.")
    original = prior()
    f = load_fields("train")
    _,k,y = truth("train")
    rows, saved = [], {}
    with actions("train") as z,np.load(OLD/"cache/net_points.npz") as ref:
        for t in TRACKS:
            index = z[t+"_index"]
            labels = np.empty((len(index),5),np.float32)
            for start in range(0,len(k),256):
                sl = slice(start,start+256)
                slots,num,before,legacy,gt = [torch.as_tensor(v[sl]).long() for v in
                    (f["slots"],k,f[t+"shape"],f[t+"geometry"],y)]
                opts = alternatives(torch.as_tensor(f["out"][sl]),slots,num,before,legacy)
                table = torch.stack([outcomes(before,d,slots//8,gt,num) for d in opts],2).numpy()
                mask = (index[:,0]>=start)&(index[:,0]<start+256)
                i,j,a = index[mask].T
                labels[mask] = table[i-start,j,a-1]
            np.testing.assert_allclose(labels[:,0],z[t+"_gain"],atol=1e-7)
            assert np.array_equal(labels[:,4],ref[t]>0)
            novel = z[t+"_x"][:,4]>0
            assert not labels[~novel,2:4].any()
            saved[t] = labels
            for a in range(6):
                use = index[:,2]==a if a else np.ones(len(index),bool)
                v = labels[use]
                row = dict(track=t,option=a,n=len(v),novel=int(novel[use].sum()),
                    **dict(zip(NAMES,(v>0).sum(0).tolist())),small_negative=int((v[:,1]<0).sum()),
                    recover_gain=int(((v[:,2]>0)&(v[:,0]>0)).sum()),
                    recover_objects=len(np.unique(index[use][v[:,2]>0,0])))
                rows.append(row)
                if a==0:
                    print(row,flush=True)
    path = CACHE/"train_labels.npz"
    np.savez(path,**saved)
    write("labels.csv",rows)
    dump(ROOT/"labels.json",dict(prior=original,source=sha(ROOT/"targets.py"),
                                 fields=NAMES,objects=len(y),sha=sha(path)))


if __name__=="__main__":
    build()
