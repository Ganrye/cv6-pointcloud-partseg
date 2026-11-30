"""Full-object part-macro Dice on selected B proposals; frozen elsewhere."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('REFINER_SOURCE',str(ROOT.parent/'light_refiner_20261118')))
MULTI=ROOT.parent/'light_refiner_multiseed_20261118'
sys.path.insert(0,str(SOURCE))
from study_common import Cache,batch,seed,sha,write_json,write_csv,metrics_for_object,summarize
from refiner_models import Refiner,forward_batch,loss_for_logits

def name_for(c,s):return f'lambda_{c:g}_seed_{s}'

def dice_data(cache,ids,device='cuda'):
    ids=np.asarray(ids,int)
    return dict(full_prob=torch.as_tensor(np.array(cache.prob[ids]),device=device),
        full_truth=torch.as_tensor(np.array(cache.truth[ids],dtype=np.int64),device=device),
        indices=torch.as_tensor(np.array(cache.candidate_idx[ids],dtype=np.int64),device=device))

def full_probabilities(logits,data,extra):
    allowed=data['allowed'];local=logits.gather(-1,allowed.clamp_min(0)[:,None,:].expand(-1,logits.shape[1],-1))
    probabilities=torch.softmax(local.masked_fill((allowed<0)[:,None,:],-1e4),dim=-1)
    return extra['full_prob'].detach().scatter(1,extra['indices'][...,None].expand(-1,-1,6),probabilities)

def dice_loss(logits,data,extra):
    prob=full_probabilities(logits,data,extra)
    gt=(extra['full_truth'][:,:,None]==data['allowed'][:,None,:]).float()
    counts=gt.sum(1);present=(counts>0)&(data['allowed']>=0)
    dice=(2*(prob*gt).sum(1)+1e-6)/(prob.sum(1)+counts+1e-6)
    return (((1-dice)*present).sum(1)/present.sum(1)).mean()

def losses(logits,data,extra,c):
    ce=loss_for_logits(logits,data);dice=dice_loss(logits,data,extra)
    return ce+c*dice,ce,dice

def baseline(s):
    import json
    info=next(m for m in json.loads((MULTI/'locked_models.json').read_text(encoding='utf-8'))['models'] if m['seed']==s)
    path=SOURCE/'models/B/final_epoch.pth' if s==42 else MULTI/info['checkpoint']
    assert sha(path)==info['checkpoint_sha256']
    return dict(name=name_for(0,s),coefficient=0.,seed=s,reused=True,checkpoint=str(path),sha256=sha(path),epoch=24,parameters=25490)

def infer(info,cache,ids,split):
    folder=ROOT/'predictions';folder.mkdir(exist_ok=True)
    path=folder/f'{split}_{info["name"]}.npz'
    if path.exists():
        with np.load(path) as a:
            assert str(a['checkpoint_sha256'])==info['sha256'] and np.array_equal(a['ids'],ids)
            return a['proposal'],a['confidence']
    checkpoint=Path(info['checkpoint']) if info['reused'] else ROOT/info['checkpoint']
    assert sha(checkpoint)==info['sha256']
    model=Refiner('B').cuda().eval();model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'])
    proposals=[];confidence=[]
    with torch.inference_mode():
        for st in range(0,len(ids),32):
            d=batch(cache,ids[st:st+32],'B');p=torch.softmax(forward_batch(model,d),-1)
            proposals.append(p.argmax(-1).cpu().numpy().astype(np.int16));confidence.append(p.max(-1).values.cpu().numpy())
    q=np.concatenate(proposals);conf=np.concatenate(confidence)
    np.savez_compressed(path,proposal=q,confidence=conf,ids=ids,checkpoint_sha256=info['sha256'])
    return q,conf

def evaluate(info,cache,ids,split,policy,save_labels=False):
    q,conf=(None,None) if info is None else infer(info,cache,ids,split)
    rows=[];labels=[]
    for j,i in enumerate(ids):
        f=np.array(cache.first[i]);g=np.array(cache.truth[i]);idx=np.array(cache.candidate_idx[i],int);z=f.copy()
        if info is not None:
            take=np.ones(409,bool) if policy=='raw' else conf[j]>=np.asarray(cache.prob[i,idx]).max(-1)
            z[idx[take]]=q[j,take]
        outside=np.ones(2048,bool);outside[idx]=False
        assert np.array_equal(z[outside],f[outside]) and np.isin(z,cache.allowed[i]).all()
        rows.append(metrics_for_object(cache.entries[i],g,f,z,cache.allowed[i]));labels.append(z)
    if save_labels:
        name='original' if info is None else info['name']
        np.savez_compressed(ROOT/'predictions'/f'{split}_{name}_{policy}_labels.npz',labels=np.stack(labels),ids=ids)
    return summarize(rows),rows
