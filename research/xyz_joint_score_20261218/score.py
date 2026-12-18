"""Cross-fitted, source-specific Platt scaling and continuous utility for XYZ."""
import sys,csv
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"xyz_dual_gate_20261218"
sys.path.insert(0,str(OLD))
from dual import TRACKS,OPTIONS,SEEDS,actions,net_correct,setup,state,sha,read,dump
from policy import Gate,context,metrics
from evaluate_choices import best_choice,apply

CACHE = ROOT/"cache"
CACHE.mkdir(exist_ok=True)
LOCK = ROOT/"selection.json"
FOLDS = 5
RIDGE = 4.


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check():
    saved = read(OLD/"verified.json")
    assert state()==saved["previous"] and sha(OLD/"selection.json")==saved["selection"]
    assert all(sha(OLD/"weights"/name)==digest for name,digest in saved["weights"].items())
    return dict(parent=sha(OLD/"verified.json"),weights=saved["weights"],prior=saved["previous"])


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))


def logit(p):
    v = np.clip(np.asarray(p,dtype=np.float64),1.e-6,1.-1.e-6)
    return np.log(v)-np.log1p(-v)


def fit(p,y):
    """Monotone logistic calibration. Penalize departure from the identity."""
    x = logit(p)
    y = np.asarray(y,dtype=float)
    initial = np.array([1.,0.])
    w = initial.copy()
    def loss(u):
        z = u[0]*x+u[1]
        return (np.logaddexp(0,z)-y*z).sum()+.5*RIDGE*np.square(u-initial).sum()
    for _ in range(40):
        v = sigmoid(w[0]*x+w[1])
        d = v-y
        r = v*(1-v)
        grad = np.array([(d*x).sum(),d.sum()])+RIDGE*(w-initial)
        off = (r*x).sum()
        h = np.array([[(r*x*x).sum()+RIDGE,off],[off,r.sum()+RIDGE]])
        step = np.linalg.solve(h,grad)
        old = loss(w)
        for trial in range(20):
            u = w-step*(.5**trial)
            u[0] = max(0.,u[0])
            if loss(u)<=old+1e-10:
                break
        else:
            break
        if np.max(np.abs(u-w))<1.e-9:
            w = u
            break
        w = u
    return w.tolist()


def calibrate(p,index,params):
    w = np.array(params,dtype=float)[index[:,2]-1]
    return sigmoid(w[:,0]*logit(p)+w[:,1])


def labels(g,ev):
    """Count correct samples gained, including replacement copies. For evaluation only."""
    i,j,a = g.index.T
    table = np.zeros((ev.n,32,6),dtype=np.int16)
    for start in range(0,ev.n,128):
        sl = slice(start,start+128)
        options = torch.from_numpy(g.options[sl]).long()
        r,y = [torch.as_tensor(z[sl]).long() for z in (g.region,ev.y)]
        for act in range(1,6):
            table[sl,:,act] = net_correct(options[:,0],options[:,act],r,y).numpy()
    return table[i,j,a]>0


def folds(c):
    group = np.empty(len(c),dtype=np.int64)
    rng = np.random.default_rng(20261218)
    for cat in np.unique(c):
        ids = rng.permutation(np.flatnonzero(c==cat))
        group[ids] = np.arange(len(ids))%FOLDS
    return group


def crossfit(p,index,y,fold):
    oof = np.empty(len(p),float)
    params = []
    for f in range(FOLDS):
        test = fold[index[:,0]]==f
        theta = [fit(p[~test&(index[:,2]==a)],y[~test&(index[:,2]==a)]) for a in range(1,6)]
        params.append(theta)
        oof[test] = calibrate(p[test],index[test],theta)
    return oof,params


def calibration_report(track,p,index,y,name):
    rows = []
    for a,group in enumerate(("all",*OPTIONS)):
        mask = index[:,2]==a if a else np.ones(len(p),dtype=bool)
        q = np.clip(p[mask].astype(float),1e-9,1-1e-9)
        truth = y[mask].astype(float)
        err = np.abs(np.bincount((10*q).astype(int),weights=q-truth)).sum()/len(q)
        rows.append(dict(track=track,method=name,option=group,n=len(q),positives=int(truth.sum()),
                         prevalence=truth.mean(),mean_p=q.mean(),brier=np.square(q-truth).mean(),
                         log_loss=-(truth*np.log(q)+(1-truth)*np.log1p(-q)).mean(),ece10=err))
    return rows


def joint_score(p,mean,sd,risk,alpha,beta,lam):
    # Gains, disagreement and exposure are all expressed in percentage points.
    return p**alpha*mean-beta*sd-lam*(1-p)*risk


class Policy:
    def __init__(self,z,t):
        self.t = t
        self.g = Gate(z,t)
        self.index = self.g.index
        self.p = self.g.p
        self.base = self.g.reg.mean(0)
        self.sd = self.g.reg.std(0)
        x = z[t+"_x"]
        # Old action features: share of edits adding a previously absent label,
        # highest proposal support on a changed point, and a label-free IoU bound.
        novel,peak = x[:,4],x[:,-2]
        assert np.all((novel>=0)&(novel<=1)&(peak>=0)&(peak<=1.00001))
        self.risk = 100*z[t+"_bound"]*(.05+.25*(1-peak)+.70*novel)
        self.fixed = read(OLD/"selection.json")["selected"][t]

    def decide(self,p,cfg,limit=5,seed=None):
        mean = self.base if seed is None else self.g.reg[seed]
        sd = self.sd if seed is None else np.zeros_like(mean)
        value = joint_score(p,mean,sd,self.risk,**cfg)
        assert np.isfinite(value).all()
        return self.g.choose(value,0.,limit)

    def threshold(self,p):
        threshold = np.where(self.index[:,2]>=3,self.fixed["ranked"],self.fixed["common"])
        return self.g.choose(np.where(p>=threshold,self.g.base,-np.inf),self.g.cfg["cut"])


def tune():
    setup()
    if LOCK.exists():
        raise FileExistsError("Selection frozen. Use a fresh experiment folder.")
    initial = check()
    ev = context("tune")
    fold = folds(ev.c)
    np.save(CACHE/"fold.npy",fold)
    grid,report,chosen,models,refs = [],[],{},{},{}
    with actions("tune") as z:
        for t in TRACKS:
            policy = Policy(z,t)
            g = policy.g
            y = labels(g,ev)
            prob,params = crossfit(g.p,g.index,y,fold)
            ref = metrics(ev,g.decide(**policy.fixed)[0])
            refs[t] = ref
            for name,v in (("raw",g.p),("rank_oof",prob)):
                report.extend(calibration_report(t,v,g.index,y,name))
            rows = []
            for alpha in (.5,1.,1.5):
                for beta in (.25,.5):
                    for lam in (.005,.025,.10,.25):
                        pred,choice = policy.decide(prob,dict(alpha=alpha,beta=beta,lam=lam))
                        result = metrics(ev,pred)
                        excess = sum(max(0,result[k]-ref[k]) for k in ("missed","zero_hit","absent_fp"))
                        rows.append(dict(track=t,alpha=alpha,beta=beta,lam=lam,excess=excess,
                                         accepted=int((choice>0).sum()),**result))
            best = min(rows,key=lambda v:(v["excess"],-v["instance"],-v["small"],v["absent_points"]))
            chosen[t] = {key:best[key] for key in ("alpha","beta","lam")}
            grid.extend(rows)
            # Only after choosing hyperparameters, refit on all tune objects.
            final = [fit(g.p[g.index[:,2]==a],y[g.index[:,2]==a]) for a in range(1,6)]
            models[t] = dict(rank=final,pooled=[fit(g.p,y)]*5,oof=params)
            np.savez_compressed(CACHE/(t+"_oof.npz"),raw=g.p,prob=prob,index=g.index,y=y)
            print(t,"fixed",ref,"oof",best,flush=True)
    write("tune_calibration.csv",report)
    write("grid.csv",grid)
    assert initial==check()
    dump(LOCK,dict(prior=initial,refs=refs,selected=chosen,params=models,groups=OPTIONS,ridge=RIDGE,
                   grid=sha(ROOT/"grid.csv"),fold=sha(CACHE/"fold.npy"),source=sha(ROOT/"score.py")))


if __name__=="__main__":
    tune()
