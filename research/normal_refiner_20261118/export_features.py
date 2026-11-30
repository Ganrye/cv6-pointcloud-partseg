"""Export frozen activation caches. Never modifies original model or dataset."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from study_common import HERE,OLD,REPO,PartNormalDataset,EVAL_SAMPLING_METHOD,backbone,seed,sha,write_json
import hashlib


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['train','val','test'],required=True)
    parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--limit',type=int)
    args=parser.parse_args();seed()
    if args.split=='test':
        lock=json.loads((HERE/'locked_models.json').read_text())
        assert lock['locked_before_test'] and all(sha(HERE/e['checkpoint'])==e['sha256'] for e in lock['models'])
    model,ck=backbone();hookvalue={}
    hook=model.convs4.register_forward_pre_hook(lambda module,inputs:hookvalue.update(feat=inputs[0]))
    ds=PartNormalDataset(root=REPO/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal',split=args.split,npoints=2048,normal_channel=True,eval_seed=42)
    ds.cache_size=0
    assert ck['split_fingerprints']==ds.split_summary['membership_sha256']
    old=json.loads((OLD/'cache/manifest.json').read_text())
    valentries={e['object_id']:e for e in old['objects']}
    entries=[]
    for i,(cat,path) in enumerate(ds.datapath):
        oid=ds.object_id(path)
        entries.append(dict(index=i,object_id=oid,category=cat,partition=valentries[oid]['partition'] if args.split=='val' else args.split))
    if args.limit:entries=entries[:args.limit]
    folder=HERE/('pilot_cache' if args.limit else 'feature_cache')/args.split
    folder.mkdir(parents=True,exist_ok=True)
    n=len(entries)
    spec=dict(features=((n,2048,128),np.float16),points=((n,2048,3),np.float32),truth=((n,2048),np.int16),
        prob=((n,2048,6),np.float32),first=((n,2048),np.int16),candidate_idx=((n,409),np.int16),
        knn_idx=((n,409,32),np.int16),category=((n,),np.int16),allowed=((n,6),np.int16),num_parts=((n,),np.int16))
    comparison=__import__('study_common').Cache(args.split,root=HERE.parent/'light_refiner_20261118/feature_cache')
    assert [e['object_id'] for e in entries]==[e['object_id'] for e in comparison.entries[:n]]
    start=0
    if (folder/'progress.json').exists():
        progress=json.loads((folder/'progress.json').read_text())
        assert progress['backbone_sha256']==sha(Path(json.loads((HERE/'protocol.json').read_text())['backbone']))
        assert progress['objects']==n
        start=progress['completed']
    arrays={}
    for key,(shape,dtype) in spec.items():
        file=folder/(key+'.npy')
        arrays[key]=np.lib.format.open_memmap(file,mode='r+' if file.exists() else 'w+',dtype=dtype,shape=shape)
        assert arrays[key].shape==shape and arrays[key].dtype==dtype
    begin=time.perf_counter();last=begin;matches=0;maxquant=0.
    with torch.inference_mode():
        for st in range(start,n,args.batch_size):
            es=entries[st:st+args.batch_size]
            pts=[];gt=[];cls=[]
            for e in es:
                key=f'{EVAL_SAMPLING_METHOD}|42|{e["object_id"]}'
                np.random.seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little'))
                p,c,g=ds[e['index']]
                pts.append(p);gt.append(g);cls.append(int(c[0]))
            for j,e in enumerate(es):
                assert np.array_equal(pts[j][:,:3],comparison.points[st+j]) and np.array_equal(gt[j],comparison.truth[st+j])
            input_points=torch.as_tensor(np.stack(pts),device='cuda');xyz=input_points[:,:,:3];labels=torch.as_tensor(cls,device='cuda')
            raw=model(input_points.transpose(1,2).contiguous(),torch.nn.functional.one_hot(labels,16).float())[0]
            feat=hookvalue['feat'].transpose(1,2).contiguous()
            assert feat.shape==(len(es),2048,128) and torch.isfinite(feat).all()
            maxquant=max(maxquant,float((feat-feat.half().float()).abs().max()))
            allowed=np.full((len(es),6),-1,np.int16);prob=np.zeros((len(es),2048,6),np.float32)
            first=np.zeros((len(es),2048),np.int16);candidate=[]
            for j,e in enumerate(es):
                legal=ds.seg_classes[e['category']];k=len(legal);allowed[j,:k]=legal
                local=raw[j,:,legal];local=local-torch.logsumexp(local,dim=-1,keepdim=True)
                pp=local.exp();ff=torch.tensor(legal,device='cuda')[pp.argmax(-1)]
                idx=pp.max(-1).values.argsort(stable=True)[:409]
                prob[j,:,:k]=pp.cpu().numpy();first[j]=ff.cpu().numpy();candidate.append(idx)
                if args.split=='val':
                    olde=valentries[e['object_id']]
                    with np.load(OLD/'cache'/olde['file']) as a:
                        assert np.array_equal(a['truth'],gt[j]) and np.array_equal(a['points'],pts[j][:,:3])
                        assert np.array_equal(a['proposal'],first[j])
                        assert np.allclose(a['proposal_prob'],prob[j,:,:k],rtol=1e-5,atol=1e-6)
                        matches+=1
            ci=torch.stack(candidate)
            centers=xyz.gather(1,ci[...,None].expand(-1,-1,3))
            # No GT is used to determine these neighbors or candidate centers.
            dist=torch.cdist(centers,xyz)
            ni=dist.argsort(dim=-1,stable=True)[:,:,:32]
            sl=slice(st,st+len(es))
            values=dict(features=feat.half().cpu().numpy(),points=np.stack(pts)[:,:,:3],truth=np.stack(gt),prob=prob,first=first,
                candidate_idx=ci.cpu().numpy(),knn_idx=ni.cpu().numpy(),category=np.array(cls),allowed=allowed,num_parts=(allowed>=0).sum(-1))
            for key,value in values.items():arrays[key][sl]=value
            if st+len(es)==n or st//64!=(st+len(es))//64:
                for a in arrays.values():a.flush()
                write_json(folder/'progress.json',dict(completed=st+len(es),objects=n,backbone_sha256=sha(Path(json.loads((HERE/'protocol.json').read_text())['backbone']))))
            now=time.perf_counter()
            if now-last>20 or st+len(es)==n:
                print(f'{args.split}: {st+len(es)}/{n}; elapsed={now-begin:.1f}s; peak GPU={torch.cuda.max_memory_allocated()/1e9:.2f}GB',flush=True);last=now
    for a in arrays.values():a.flush()
    hook.remove()
    write_json(folder/'manifest.json',dict(complete=True,split=args.split,objects=entries,split_summary=ds.split_summary,
        protocol_sha256=sha(HERE/'protocol.json'),backbone_sha256=sha(Path(json.loads((HERE/'protocol.json').read_text())['backbone'])),
        feature='128-channel post-ReLU activation supplied to convs4',feature_dtype='float16',feature_max_abs_quantization_error=maxquant,
        source_val_matches_this_export=matches,seconds=time.perf_counter()-begin,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,sampling=ds.eval_sampling,
        array_bytes={k:(folder/(k+'.npy')).stat().st_size for k in arrays}))
    print(f'Completed frozen feature export: {folder}',flush=True)


if __name__=='__main__':main()
