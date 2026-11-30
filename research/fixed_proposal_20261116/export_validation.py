"""Export aligned frozen-model proposals and inference-only gate features."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=Path('F:/cv lab/github-review/cv6-pointcloud-partseg')
sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'models'))
from data_utils.ShapeNetDataLoader import PartNormalDataset

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def partition(entries):
    for cat in sorted({e['category'] for e in entries}):
        group=sorted([e for e in entries if e['category']==cat],key=lambda e:hashlib.sha256(f"20261116|{e['object_id']}".encode()).hexdigest())
        n=max(1,int(len(group)*.2))
        assert len(group)>2*n
        for i,e in enumerate(group):e['partition']='tune' if i<n else 'audit' if i<2*n else 'fit'
    return entries

def masked_logp(raw,allowed):
    values=raw.gather(2,allowed[:,None,:].expand(-1,raw.shape[1],-1))
    return values-torch.logsumexp(values,dim=-1,keepdim=True)

def features(xyz,p,q,labels,allowed,candidate_idx,first,proposal):
    """No truth input. Raw probability vectors are restricted to the object's legal parts."""
    b,n,k=p.shape;m=candidate_idx.shape[1]
    gather=lambda a: a.gather(1,candidate_idx[...,None].expand(-1,-1,a.shape[-1]))
    pf,qf=gather(p),gather(q)
    f=first.gather(1,candidate_idx);r=proposal.gather(1,candidate_idx)
    ptop=pf.topk(2,dim=-1).values;qtop=qf.topk(2,dim=-1).values
    ce=-(pf*pf.clamp_min(1e-9).log()).sum(-1);qe=-(qf*qf.clamp_min(1e-9).log()).sum(-1)
    # all category part IDs are unique; gather probabilities by local argmax indices
    fi=pf.argmax(-1);ri=qf.argmax(-1)
    pforr=pf.gather(-1,ri[...,None]).squeeze(-1);qforf=qf.gather(-1,fi[...,None]).squeeze(-1)
    center=gather(xyz)
    dist=torch.cdist(center,xyz)
    nd,nn=dist.topk(16,dim=-1,largest=False)
    fn=first[:,None,:].expand(-1,m,-1).gather(2,nn)
    rn=proposal[:,None,:].expand(-1,m,-1).gather(2,nn)
    support=torch.stack([(fn==f[...,None]).float().mean(-1),(fn==r[...,None]).float().mean(-1),
                         (rn==f[...,None]).float().mean(-1),(rn==r[...,None]).float().mean(-1)],-1)
    mean=(pf+qf)/2
    js=.5*((pf*(pf.clamp_min(1e-9).log()-mean.clamp_min(1e-9).log())).sum(-1)+(qf*(qf.clamp_min(1e-9).log()-mean.clamp_min(1e-9).log())).sum(-1))
    scalar=torch.stack([ptop[...,0],qtop[...,0],ptop[...,0]-ptop[...,1],qtop[...,0]-qtop[...,1],ce,qe,pforr,qforf,js,nd[...,-1]],-1)
    cat=torch.nn.functional.one_hot(labels,16).float()[:,None,:].expand(-1,m,-1)
    result=torch.cat([center,scalar,support,cat,torch.nn.functional.one_hot(f,50).float(),torch.nn.functional.one_hot(r,50).float()],-1)
    names=['x','y','z','first_conf','proposal_conf','first_margin','proposal_margin','first_entropy','proposal_entropy','first_p_proposal_label','proposal_p_first_label','js_divergence','knn_radius',
        'first_neighbors_support_first','first_neighbors_support_proposal','proposal_neighbors_support_first','proposal_neighbors_support_proposal']+[f'category_{i}' for i in range(16)]+[f'first_label_{i}' for i in range(50)]+[f'proposal_label_{i}' for i in range(50)]
    assert result.shape[-1]==len(names)
    return result,names

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('Expected the available local CUDA GPU')
    device='cuda';models=[];sources=[]
    for name,normal in [('P3_XYZ',False),('P3_XYZ_normals',True)]:
        path=REPO/'log/part_seg'/name/'checkpoints/best_model.pth'
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['model']=='pointnet_part_seg' and ck['normal_channel']==normal and ck['selection_split']=='val'
        model=importlib.import_module(ck['model']).get_model(50,normal_channel=normal).to(device).eval()
        model.load_state_dict(ck['model_state_dict'],strict=True)
        for param in model.parameters():param.requires_grad_(False)
        models.append(model);sources.append(dict(name=name,path=str(path),sha256=sha(path),epoch=int(ck['epoch'])+1,split_fingerprints=ck['split_fingerprints']))
    ds=PartNormalDataset(root=REPO/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal',split='val',npoints=2048,normal_channel=True,eval_seed=42)
    assert all(s['split_fingerprints']==ds.split_summary['membership_sha256'] for s in sources)
    entries=partition([dict(object_id=ds.object_id(path),category=cat,index=i,file=f'objects/{i:04d}.npz') for i,(cat,path) in enumerate(ds.datapath)])
    if args.limit:entries=entries[:args.limit]
    target=HERE/('pilot_cache' if args.limit else 'cache');(target/'objects').mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter();last=begin
    with torch.inference_mode():
        for start in range(0,len(entries),args.batch_size):
            batch=entries[start:start+args.batch_size]
            # A category-specific batch avoids padding/illegal-part probability artifacts.
            # Mixed dataset batches are evaluated once, then features grouped by category.
            pts,cl,gt=zip(*(ds[e['index']] for e in batch))
            points=torch.as_tensor(np.stack(pts),device=device);labels=torch.as_tensor(np.asarray(cl).reshape(-1),device=device,dtype=torch.long)
            onehot=torch.nn.functional.one_hot(labels,16).float()
            first_raw=models[0](points[:,:,:3].transpose(1,2).contiguous(),onehot)[0]
            proposal_raw=models[1](points.transpose(1,2).contiguous(),onehot)[0]
            for cat in sorted({e['category'] for e in batch}):
                ix=[i for i,e in enumerate(batch) if e['category']==cat];ii=torch.as_tensor(ix,device=device)
                allowed=torch.as_tensor(ds.seg_classes[cat],device=device).expand(len(ix),-1)
                p=masked_logp(first_raw[ii],allowed).exp();q=masked_logp(proposal_raw[ii],allowed).exp()
                f=allowed.gather(1,p.argmax(-1));r=allowed.gather(1,q.argmax(-1))
                # Stable sort gives reproducible tie handling and does not use GT.
                c=p.max(-1).values.argsort(dim=1,stable=True)[:,:409]
                x,names=features(points[ii,:,:3],p,q,labels[ii],allowed,c,f,r)
                for j,bi in enumerate(ix):
                    e=batch[bi]
                    arrays=dict(points=points[bi,:,:3].cpu().numpy(),truth=np.asarray(gt[bi],dtype=np.int16),
                        first=f[j].cpu().numpy().astype(np.int16),proposal=r[j].cpu().numpy().astype(np.int16),
                        candidate_idx=c[j].cpu().numpy().astype(np.int16),features=x[j].cpu().numpy().astype(np.float32),
                        first_prob=p[j].cpu().numpy(),proposal_prob=q[j].cpu().numpy(),allowed=allowed[j].cpu().numpy().astype(np.int16))
                    assert np.isfinite(arrays['features']).all() and np.isin(arrays['truth'],arrays['allowed']).all()
                    path=target/e['file']
                    if path.exists():
                        with np.load(path) as old:
                            for key in arrays:
                                if not np.allclose(old[key],arrays[key],rtol=1e-5,atol=1e-6):raise ValueError(f'Cache differs: {path} {key}')
                    else:np.savez_compressed(path,**arrays)
            now=time.perf_counter()
            if now-last>=15 or start+len(batch)>=len(entries):
                print(f'Exported {start+len(batch)}/{len(entries)} objects; elapsed={now-begin:.1f}s; peakGPU={torch.cuda.max_memory_allocated()/1e9:.2f}GB',flush=True);last=now
    manifest=dict(schema='fixed-proposal-v1',scope='paired frozen-model validation inference; no test data',sources=sources,
        dataset_splits=ds.split_summary,sampling=ds.eval_sampling,feature_names=names,objects=entries,
        protocol_sha256=sha(HERE/'protocol.json'),export_script_sha256=sha(__file__),
        seconds=time.perf_counter()-begin,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),deterministic=True)
    (target/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(objects=len(entries),cache=str(target),seconds=manifest['seconds'])),flush=True)

if __name__=='__main__':main()
