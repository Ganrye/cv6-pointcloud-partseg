"""Shared paths, deterministic frozen-backbone extraction and metrics."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
import random
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=Path('F:/cv lab/github-review/cv6-pointcloud-partseg')
OLD=HERE.parent/'fixed_proposal_20261116'
sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'models'))
from data_utils.ShapeNetDataLoader import PartNormalDataset, EVAL_SAMPLING_METHOD


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def seed(seed=42):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def backbone():
    protocol=json.loads((HERE/'protocol.json').read_text())
    path=Path(protocol['backbone'])
    assert sha(path)==protocol['backbone_sha256']
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['model']=='pointnet_part_seg' and ck['normal_channel']
    model=importlib.import_module(ck['model']).get_model(50,normal_channel=True).cuda().eval()
    model.load_state_dict(ck['model_state_dict'],strict=True)
    for p in model.parameters():p.requires_grad_(False)
    return model,ck


class Cache:
    fields=['features','points','truth','prob','first','candidate_idx','knn_idx','category','allowed','num_parts']
    def __init__(self,split,root=None):
        self.root=(HERE/'feature_cache' if root is None else Path(root))/split
        self.meta=json.loads((self.root/'manifest.json').read_text())
        assert self.meta['complete']
        self.entries=self.meta['objects']
        self.arrays={k:np.load(self.root/(k+'.npy'),mmap_mode='r') for k in self.fields}
        for k,v in self.arrays.items():setattr(self,k,v)
    def __len__(self):return len(self.entries)


def batch(cache,ids,variant,device='cuda'):
    ids=np.asarray(ids,dtype=int)
    idx=np.asarray(cache.candidate_idx[ids],dtype=np.int64)
    b,m=idx.shape
    take=lambda arr:np.asarray(arr[ids[:,None],idx])
    fullfeat=None
    if variant=='C':
        fullfeat=torch.as_tensor(np.array(cache.features[ids]),device=device).float()
        feat=fullfeat.gather(1,torch.as_tensor(idx,device=device)[...,None].expand(-1,-1,128))
    else:
        feat=torch.as_tensor(take(cache.features),device=device).float()
    center=take(cache.points)
    prob=take(cache.prob)
    allowed=np.asarray(cache.allowed[ids],dtype=np.int64)
    legal=allowed>=0
    inds=np.broadcast_to(allowed[:,None,:],(b,m,6)).copy()
    indices=torch.as_tensor(inds.clip(0),device=device)
    mask=torch.as_tensor(np.broadcast_to(legal[:,None,:],(b,m,6)).copy(),device=device)
    p=torch.as_tensor(prob,device=device)
    padded=torch.zeros((b,m,50),device=device)
    padded.scatter_add_(2,indices,p*mask)
    legal50=torch.zeros_like(padded,dtype=torch.bool)
    for j in range(6):
        legal50.scatter_(2,indices[:,:,j:j+1],legal50.gather(2,indices[:,:,j:j+1])|mask[:,:,j:j+1])
    base=torch.where(legal50,padded.clamp_min(1e-12).log(),-1e4)
    cat=torch.nn.functional.one_hot(torch.as_tensor(np.asarray(cache.category[ids],dtype=np.int64),device=device),16).float()
    result=dict(feat=feat,xyz=torch.as_tensor(center,device=device),prob=padded,base=base,legal50=legal50,
        cat=cat,allowed=torch.as_tensor(allowed,device=device),truth=torch.as_tensor(take(cache.truth).astype(np.int64),device=device),
        first=torch.as_tensor(take(cache.first).astype(np.int64),device=device))
    # Training weights use GT; neither geometry nor forward() receives this field.
    fullgt=np.asarray(cache.truth[ids]);counts=(fullgt[:,:,None]==allowed[:,None,:]).sum(1)
    small=(counts>0)&(counts<=102)&legal
    small_target=np.any((take(cache.truth)[:,:,None]==allowed[:,None,:])&small[:,None,:],axis=2)
    result['small_gt']=torch.as_tensor(small_target,device=device)
    if variant in ('B','C'):
        nn=np.asarray(cache.knn_idx[ids],dtype=np.int64)
        neighbor=np.asarray(cache.points[ids[:,None,None],nn])
        rel=neighbor-center[:,:,None,:]
        radius=np.maximum(np.sqrt((rel*rel).sum(-1)).max(-1,keepdims=True),1e-6)
        geometry=np.concatenate([rel,rel/radius[:,:,:,None],np.sqrt((rel*rel).sum(-1,keepdims=True))],axis=-1)
        result['geometry']=torch.as_tensor(geometry,device=device)
    if variant=='C':
        result['context']=torch.cat([fullfeat,torch.as_tensor(np.asarray(cache.points[ids]),device=device)],dim=-1)
    return result


def metrics_for_object(entry,g,f,z,allowed,selected=None,q=None):
    prs=[]
    for part in allowed:
        if part<0:continue
        gt=g==part;n=int(gt.sum());p0=f==part;p1=z==part
        t0=int((gt&p0).sum());t1=int((gt&p1).sum());n0=int(p0.sum());n1=int(p1.sum())
        u0=n+n0-t0;u1=n+n1-t1
        row=dict(object_id=entry['object_id'],category=entry['category'],part=int(part),gt=n,small=0<n<=102,
            first_tp=t0,tp=t1,first_predicted=n0,predicted=n1,first_fp=n0-t0,fp=n1-t1,
            first_iou=t0/u0 if u0 else 1.,iou=t1/u1 if u1 else 1.,
            recovered=int((gt&(f!=g)&(z==g)).sum()),harm=int((gt&(f==g)&(z!=g)).sum()),
            added_fp=int((~gt&p1&~p0).sum()),removed_fp=int((~gt&p0&~p1).sum()),
            new_absent=bool(n==0 and n0==0 and n1>0))
        if selected is not None and q is not None:
            wrong=gt&(f!=g)
            row.update(initial_wrong=int(wrong.sum()),not_selected=int((wrong&~selected).sum()),
                proposal_wrong=int((wrong&selected&(q!=g)).sum()),correct_proposal_available=int((wrong&selected&(q==g)).sum()))
            assert row['initial_wrong']==row['not_selected']+row['proposal_wrong']+row['correct_proposal_available']
        prs.append(row)
    obj=dict(object_id=entry['object_id'],category=entry['category'],points=len(g),initial_wrong=int((f!=g).sum()),
        wrong_to_right=int(((f!=g)&(z==g)).sum()),right_to_wrong=int(((f==g)&(z!=g)).sum()),changed=int((f!=z).sum()),
        first_instance_iou=float(np.mean([p['first_iou'] for p in prs])),instance_iou=float(np.mean([p['iou'] for p in prs])))
    return obj,prs


def summarize(results):
    objs=[r for r,p in results];parts=[p for r,prs in results for p in prs]
    small=[p for p in parts if p['small']];wholly=[p for p in small if p['first_tp']==0]
    cats=sorted({r['category'] for r in objs})
    r=dict(objects=len(objs),instance_miou=float(np.mean([r['instance_iou'] for r in objs])),
        class_miou=float(np.mean([np.mean([r['instance_iou'] for r in objs if r['category']==c]) for c in cats])),
        wrong_to_right=sum(o['wrong_to_right'] for o in objs),right_to_wrong=sum(o['right_to_wrong'] for o in objs),
        changed=sum(o['changed'] for o in objs),small_instances=len(small),
        small_mean_iou=float(np.mean([p['iou'] for p in small])) if small else None,
        small_gt_points=sum(p['gt'] for p in small),small_tp=sum(p['tp'] for p in small),small_fp=sum(p['fp'] for p in small),
        small_wrong_to_right=sum(p['recovered'] for p in small),small_right_to_wrong=sum(p['harm'] for p in small),
        small_added_fp=sum(p['added_fp'] for p in small),small_removed_fp=sum(p['removed_fp'] for p in small),
        initial_wholly_missed_small=len(wholly),wholly_missed_small_any_recovered=sum(p['tp']>0 for p in wholly),
        wholly_missed_small_half_recovered=sum(p['tp']*2>=p['gt'] for p in wholly),
        final_wholly_missed_small=sum(p['tp']==0 for p in small),newly_wholly_lost_small=sum(p['first_tp']>0 and p['tp']==0 for p in small),
        new_absent_part_activations=sum(p['new_absent'] for p in parts))
    r['small_recall']=r['small_tp']/r['small_gt_points'] if r['small_gt_points'] else None
    denom=r['small_tp']+r['small_fp'];r['small_precision']=r['small_tp']/denom if denom else None
    r['net_fixed']=r['wrong_to_right']-r['right_to_wrong']
    r['small_net_fixed']=r['small_wrong_to_right']-r['small_right_to_wrong']
    if parts and 'correct_proposal_available' in parts[0]:
        r['beneficial_proposals']=sum(p['correct_proposal_available'] for p in parts)
        r['small_beneficial_proposals']=sum(p['correct_proposal_available'] for p in small)
    return r
