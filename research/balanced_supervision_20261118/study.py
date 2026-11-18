"""Final classifier-only fine tuning: full 50-label CE plus object/part-macro Dice."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import hashlib
import json
import random
import sys
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('NORMAL_REFINER_SOURCE', str(ROOT.parent/'normal_refiner_20261118')))
sys.path.insert(0,str(SOURCE))
from study_common import Cache,metrics_for_object,summarize

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def source_checkpoint():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    assert sha(p['backbone'])==p['backbone_sha256']
    return torch.load(p['backbone'],map_location='cpu',weights_only=False)

class Classifier(nn.Module):
    def __init__(self,checkpoint=None):
        super().__init__();self.linear=nn.Linear(128,50)
        c=source_checkpoint() if checkpoint is None else checkpoint
        self.linear.weight.data.copy_(c['model_state_dict']['convs4.weight'].squeeze(-1))
        self.linear.bias.data.copy_(c['model_state_dict']['convs4.bias'])
    def forward(self,features):return self.linear(features)

def data_batch(cache,ids,device='cuda'):
    ix=np.asarray(ids,dtype=int)
    return dict(features=torch.as_tensor(np.array(cache.features[ix]),device=device).float(),
        truth=torch.as_tensor(np.array(cache.truth[ix],dtype=np.int64),device=device),
        allowed=torch.as_tensor(np.array(cache.allowed[ix],dtype=np.int64),device=device))

def legal_prob(logits,allowed):
    values=logits.gather(-1,allowed.clamp_min(0)[:,None,:].expand(-1,logits.shape[1],-1))
    return torch.softmax(values.masked_fill((allowed<0)[:,None,:],-1e4),dim=-1)

def dice_loss(logits,truth,allowed):
    probabilities=legal_prob(logits,allowed)
    gt=(truth[:,:,None]==allowed[:,None,:]).float()
    counts=gt.sum(1);present=(counts>0)&(allowed>=0)
    assert present.any(1).all()
    intersection=(probabilities*gt).sum(1)
    dice=(2*intersection+1e-6)/(probabilities.sum(1)+counts+1e-6)
    return (((1-dice)*present).sum(1)/present.sum(1)).mean()

def losses(logits,truth,allowed,coefficient):
    # Original pointwise NLL over all 50 classes; no class/point weighting.
    ce=torch.nn.functional.cross_entropy(logits.reshape(-1,50),truth.reshape(-1))
    dice=dice_loss(logits,truth,allowed)
    return ce+coefficient*dice,ce,dice

def name_for(value,training_seed):return f'lambda_{value:g}_seed_{training_seed}'

def evaluate(model,cache,ids,prediction_path=None):
    if model is not None:model.eval()
    results=[];predictions=[]
    with torch.inference_mode():
        for st in range(0,len(ids),32):
            ix=np.asarray(ids[st:st+32],int)
            if model is None:z=np.array(cache.first[ix])
            else:
                d=data_batch(cache,ix);local=legal_prob(model(d['features']),d['allowed']).argmax(-1)
                z=d['allowed'].gather(1,local).cpu().numpy().astype(np.int16)
            for j,i in enumerate(ix):
                results.append(metrics_for_object(cache.entries[i],np.array(cache.truth[i]),np.array(cache.first[i]),z[j],cache.allowed[i]))
            predictions.append(z)
    if prediction_path is not None:
        prediction_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(prediction_path,labels=np.concatenate(predictions),ids=np.array(ids))
    return summarize(results),results
