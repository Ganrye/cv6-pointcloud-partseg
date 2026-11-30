"""Fixed-epoch B replication; train all seeds before evaluating any new test result."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('REFINER_SOURCE', str(ROOT.parent / 'light_refiner_20261118')))
sys.path.insert(0, str(SOURCE))
from study_common import Cache, batch, seed, sha, write_json, write_csv, metrics_for_object, summarize
from refiner_models import Refiner, forward_batch, loss_for_logits


def protocol():
    value = dict(date='2026-11-18', variant='B', seeds=[42,7,123,2026,3407],
        existing_seed=42, new_seeds=[7,123,2026,3407], epochs=24, batch_objects=32,
        checkpoint_rule='fixed final epoch 24, no epoch/seed selection on dev, audit or test',
        policies=['raw','confidence'], confidence_rule='new legal max probability >= initial legal max probability',
        scope='head initialization and train object order only; frozen backbone, data membership, sampled points, candidate selection, loss and architecture unchanged',
        shuffle='RandomState(training_seed * 1000 + epoch); seed42 identical to original 42000+epoch',
        reuse='seed42 final checkpoint reused from previous experiment, verified by SHA256 and repeated metrics',
        source_protocol_sha256=sha(SOURCE/'protocol.json'), source_checkpoint_sha256=sha(SOURCE/'models/B/final_epoch.pth'),
        implementation={name:sha(SOURCE/name) for name in ['study_common.py','refiner_models.py']},
        cache_manifests={split:sha(SOURCE/'feature_cache'/split/'manifest.json') for split in ['train','val','test']},
        runner_sha256=sha(Path(__file__)),
        limitations=['same fixed backbone and fixed sampled data, not full pipeline retraining',
            'seed42 and original test results previously examined; this is a follow-up replication',
            '5 seeds include 1 previous run and 4 new runs; no best-seed reporting',
            'confidence filter is the positive secondary configuration from the first study, not its original primary checkpoint-selection success'])
    path=ROOT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8'))==value, 'Protocol changed; use a new experiment directory'
    else:write_json(path,value)
    return value


def train_one(s, train, p):
    folder=ROOT/'models'/f'seed_{s}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        info=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        assert info['protocol_sha256']==sha(ROOT/'protocol.json')
        assert sha(folder/'final_epoch.pth')==info['checkpoint_sha256']
        return info
    seed(s);torch.cuda.reset_peak_memory_stats()
    model=Refiner('B').cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=24,eta_min=.0001)
    start_epoch=1;log=[];elapsed=0.
    if (folder/'last.pth').exists():
        ck=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==sha(ROOT/'protocol.json') and ck['seed']==s
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cuda()
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        log=ck['log'];elapsed=ck['elapsed'];start_epoch=ck['epoch']+1
    started=time.perf_counter()
    for epoch in range(start_epoch,25):
        model.train();total=0.;t=time.perf_counter();lr=optimizer.param_groups[0]['lr']
        order=np.random.RandomState(s*1000+epoch).permutation(len(train))
        for st in range(0,len(order),32):
            ids=order[st:st+32];data=batch(train,ids,'B')
            optimizer.zero_grad(set_to_none=True)
            loss=loss_for_logits(forward_batch(model,data),data)
            assert torch.isfinite(loss)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            assert torch.isfinite(norm)
            optimizer.step();total+=float(loss.detach())*len(ids)
        scheduler.step()
        row=dict(seed=s,epoch=epoch,train_weighted_ce=total/len(train),learning_rate=lr,seconds=time.perf_counter()-t)
        log.append(row);write_csv(folder/'training_curve.csv',log)
        torch.save(dict(seed=s,epoch=epoch,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),log=log,elapsed=elapsed+time.perf_counter()-started,
            protocol_sha256=sha(ROOT/'protocol.json')),folder/'last.pth')
        print(f'seed {s} epoch {epoch:02d}/24 loss={row["train_weighted_ce"]:.5f} {row["seconds"]:.1f}s',flush=True)
    torch.save(dict(variant='B',seed=s,epoch=24,state_dict=model.state_dict(),protocol_sha256=sha(ROOT/'protocol.json')),folder/'final_epoch.pth')
    info=dict(seed=s,checkpoint=str((folder/'final_epoch.pth').relative_to(ROOT)),checkpoint_sha256=sha(folder/'final_epoch.pth'),
        protocol_sha256=sha(ROOT/'protocol.json'),parameters=sum(p.numel() for p in model.parameters()),
        epochs=24,elapsed=elapsed+time.perf_counter()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,reused=False)
    write_json(folder/'complete.json',info)
    return info


def infer(info,cache,ids,split):
    folder=ROOT/'predictions';folder.mkdir(exist_ok=True)
    path=folder/f'{split}_seed_{info["seed"]}.npz'
    if path.exists():
        with np.load(path) as a:
            assert str(a['checkpoint_sha256'])==info['checkpoint_sha256']
            return a['proposal'].copy(),a['confidence'].copy()
    checkpoint=(SOURCE/'models/B/final_epoch.pth') if info['reused'] else ROOT/info['checkpoint']
    assert sha(checkpoint)==info['checkpoint_sha256']
    model=Refiner('B').cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'])
    proposal=[];confidence=[]
    with torch.inference_mode():
        for st in range(0,len(ids),32):
            data=batch(cache,ids[st:st+32],'B')
            prob=torch.softmax(forward_batch(model,data),dim=-1)
            proposal.append(prob.argmax(-1).cpu().numpy().astype(np.int16));confidence.append(prob.max(-1).values.cpu().numpy())
    q=np.concatenate(proposal);conf=np.concatenate(confidence)
    np.savez_compressed(path,proposal=q,confidence=conf,ids=ids,checkpoint_sha256=info['checkpoint_sha256'])
    return q,conf


def evaluate_all(infos):
    summaries=[];objects=[];categories=[]
    val,test=Cache('val'),Cache('test')
    splits=[('development',val,np.array([i for i,e in enumerate(val.entries) if e['partition'] in ['fit','tune']])),
        ('audit',val,np.array([i for i,e in enumerate(val.entries) if e['partition']=='audit'])),('test',test,np.arange(len(test)))]
    for split,cache,ids in splits:
        configurations=[(None,'keep')]+[(info,policy) for info in infos for policy in ['raw','confidence']]
        for info,policy in configurations:
            s=-1 if info is None else info['seed']
            q,conf=(None,None) if info is None else infer(info,cache,ids,split)
            rows=[]
            for j,i in enumerate(ids):
                g=np.array(cache.truth[i]);f=np.array(cache.first[i]);idx=np.asarray(cache.candidate_idx[i],dtype=int)
                z=f.copy();selected=np.zeros(2048,bool);selected[idx]=True
                if info is not None:
                    take=np.ones(len(idx),bool) if policy=='raw' else conf[j]>=np.asarray(cache.prob[i,idx]).max(-1)
                    z[idx[take]]=q[j,take]
                assert np.array_equal(z[~selected],f[~selected])
                assert np.isin(z,np.asarray(cache.allowed[i])[np.asarray(cache.allowed[i])>=0]).all()
                result=metrics_for_object(cache.entries[i],g,f,z,cache.allowed[i]);rows.append(result)
                objects.append(dict(split=split,seed=s,policy=policy,**result[0]))
            stats=summarize(rows);summaries.append(dict(split=split,seed=s,policy=policy,**stats))
            for cat in sorted({o['category'] for o,p in rows}):
                categories.append(dict(split=split,seed=s,policy=policy,category=cat,**summarize([r for r in rows if r[0]['category']==cat])))
            print(f'{split} seed={s} {policy} Instance={stats["instance_miou"]*100:.4f} small={stats["small_mean_iou"]*100:.4f}',flush=True)
    write_csv(ROOT/'evaluation_summary.csv',summaries);write_csv(ROOT/'evaluation_per_object.csv',objects);write_csv(ROOT/'evaluation_category.csv',categories)
    write_json(ROOT/'evaluation_complete.json',dict(complete=True,locked_models_sha256=sha(ROOT/'locked_models.json'),summary_rows=len(summaries)))


def main():
    ROOT.mkdir(exist_ok=True);p=protocol();seed()
    train=Cache('train');assert len(train)==12105
    infos=[dict(seed=42,reused=True,checkpoint='original/models/B/final_epoch.pth',
        checkpoint_sha256=p['source_checkpoint_sha256'],epochs=24,parameters=25490)]
    for s in p['new_seeds']:infos.append(train_one(s,train,p))
    lock=dict(protocol_sha256=sha(ROOT/'protocol.json'),models=infos,all_checkpoints_fixed_before_new_seed_evaluation=True,
        no_checkpoint_selection=True,no_seed_selection=True)
    lockpath=ROOT/'locked_models.json'
    if lockpath.exists():assert json.loads(lockpath.read_text(encoding='utf-8'))==lock
    else:write_json(lockpath,lock)
    evaluate_all(infos)


if __name__=='__main__':main()
