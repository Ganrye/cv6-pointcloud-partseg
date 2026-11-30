"""Train only A/B/C heads, select on development, lock all choices before audit/test."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from study_common import HERE,Cache,batch,seed,sha,write_json,write_csv,metrics_for_object,summarize
from refiner_models import Refiner,forward_batch,loss_for_logits


def evaluate(model,cache,ids,variant,batch_size=32,policies=('raw',),traces=None):
    if model is not None:model.eval()
    results={policy:[] for policy in policies}
    predictions=[]
    started=time.perf_counter()
    with torch.inference_mode():
        for st in range(0,len(ids),batch_size):
            ix=np.asarray(ids[st:st+batch_size],int)
            if variant=='keep':
                pred=None
            else:
                data=batch(cache,ix,variant)
                logits=forward_batch(model,data)
                prob=torch.softmax(logits,dim=-1)
                pred=prob.argmax(-1).cpu().numpy().astype(np.int16)
                conf=prob.max(-1).values.cpu().numpy()
            for j,i in enumerate(ix):
                g=np.array(cache.truth[i]);f=np.array(cache.first[i]);idx=np.array(cache.candidate_idx[i],dtype=int)
                q=f.copy()
                if pred is not None:q[idx]=pred[j]
                selected=np.zeros(2048,bool);selected[idx]=True
                for policy in policies:
                    z=f.copy()
                    if policy=='raw':z=q.copy()
                    elif policy=='confidence':
                        take=conf[j]>=np.asarray(cache.prob[i,idx]).max(-1)
                        z[idx[take]]=q[idx[take]]
                    elif policy=='oracle':
                        take=(f[idx]!=g[idx])&(q[idx]==g[idx]);z[idx[take]]=q[idx[take]]
                    elif policy!='keep':raise ValueError(policy)
                    results[policy].append(metrics_for_object(cache.entries[i],g,f,z,cache.allowed[i],selected,q))
                if traces is not None:
                    probabilities=np.asarray(cache.prob[i,idx]).max(-1) if pred is None else conf[j]
                    predictions.append(dict(cache_index=int(i),first=f,truth=g,proposal=q,candidate_idx=idx.astype(np.int16),proposal_confidence=probabilities))
    summaries={policy:summarize(rows) for policy,rows in results.items()}
    for r in summaries.values():r['evaluation_seconds']=time.perf_counter()-started
    if traces is not None:
        (traces/'objects').mkdir(parents=True,exist_ok=True)
        entries=[]
        for j,p in enumerate(predictions):
            i=p.pop('cache_index');file=f'objects/{j:04d}.npz'
            np.savez_compressed(traces/file,**p)
            entries.append({**cache.entries[i],'cache_index':i,'file':file})
        write_json(traces/'manifest.json',dict(variant=variant,source_cache=str(cache.root),objects=entries,
            description='raw proposal replaces candidates only; GT is for offline diagnostics, never a model input'))
    return summaries,results


def eligible(summary,baseline):
    return summary['instance_miou']>=baseline['instance_miou']-.002 and summary['class_miou']>=baseline['class_miou']-.005


def selection_key(summary):
    return summary['small_mean_iou'],summary['instance_miou'],-summary['right_to_wrong']


def train_one(variant,train,val,dev_ids,baseline,args):
    root=HERE/'models'/variant;root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():
        info=json.loads((root/'complete.json').read_text())
        assert info['protocol_sha256']==sha(HERE/'protocol.json')
        assert sha(root/'best.pth')==info['checkpoint_sha256']
        print(f'{variant} already complete',flush=True)
        return info
    seed(42)
    model=Refiner(variant).cuda()
    parameters=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.0001)
    log=[];begin=time.perf_counter();first_epoch=1
    best=dict(baseline);best_epoch=0
    # Source backbone is never present in the optimization graph.
    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if not (root/'last.pth').exists():
        torch.save(dict(variant=variant,epoch=0,state_dict=best_state,development_metrics=best,protocol_sha256=sha(HERE/'protocol.json')),root/'best.pth')
    if (root/'last.pth').exists():
        last=torch.load(root/'last.pth',map_location='cpu',weights_only=False)
        assert last['protocol_sha256']==sha(HERE/'protocol.json') and last['epochs']==args.epochs
        model.load_state_dict(last['state_dict']);optimizer.load_state_dict(last['optimizer']);scheduler.load_state_dict(last['scheduler'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cuda()
        log=last['log'];first_epoch=last['epoch']+1
        checkpoint=torch.load(root/'best.pth',map_location='cpu',weights_only=False)
        best=checkpoint['development_metrics'];best_epoch=checkpoint['epoch']
        torch.set_rng_state(last['torch_rng']);torch.cuda.set_rng_state(last['cuda_rng'])
    print(f'Train {variant}: parameters={parameters}; objects={len(train)}; epochs={args.epochs}',flush=True)
    for epoch in range(first_epoch,args.epochs+1):
        model.train();loss_sum=0.;steps=0;point_weights=0.;t=time.perf_counter()
        order=np.random.RandomState(42000+epoch).permutation(len(train))
        lr=float(optimizer.param_groups[0]['lr'])
        for st in range(0,len(order),args.batch_size):
            ids=order[st:st+args.batch_size]
            data=batch(train,ids,variant)
            optimizer.zero_grad(set_to_none=True)
            logits=forward_batch(model,data)
            loss=loss_for_logits(logits,data)
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {variant}/{epoch}')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
            optimizer.step();loss_sum+=float(loss.detach())*len(ids);steps+=1
        scheduler.step()
        dev,_=evaluate(model,val,dev_ids,variant,args.batch_size)
        dev=dev['raw'];valid=eligible(dev,baseline)
        improved=valid and selection_key(dev)>selection_key(best)
        if improved:
            best=dict(dev);best_epoch=epoch
            torch.save(dict(variant=variant,epoch=epoch,state_dict=model.state_dict(),development_metrics=dev,
                parameters=parameters,protocol_sha256=sha(HERE/'protocol.json')),root/'best.pth')
        row=dict(epoch=epoch,train_weighted_ce=loss_sum/len(train),learning_rate=lr,seconds=time.perf_counter()-t,
            satisfies_global_guards=valid,selected=improved,**{f'dev_{k}':v for k,v in dev.items()})
        log.append(row);write_csv(root/'training_curve.csv',log)
        torch.save(dict(variant=variant,epoch=epoch,epochs=args.epochs,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            log=log,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),protocol_sha256=sha(HERE/'protocol.json')),root/'last.pth')
        print(f'{variant} epoch {epoch:02d}/{args.epochs}: loss={row["train_weighted_ce"]:.4f}; dev Inst={dev["instance_miou"]*100:.3f} Class={dev["class_miou"]*100:.3f} small={dev["small_mean_iou"]*100:.3f}; guard={valid}; best={best_epoch}; {row["seconds"]:.1f}s',flush=True)
    info=dict(variant=variant,parameters=parameters,epochs=args.epochs,selected_epoch=best_epoch,development=best,
        checkpoint=str((root/'best.pth').relative_to(HERE)),checkpoint_sha256=sha(root/'best.pth'),protocol_sha256=sha(HERE/'protocol.json'),
        seconds=time.perf_counter()-begin,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
    write_json(root/'complete.json',info)
    return info


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['A','B','C','all'],default='all')
    parser.add_argument('--epochs',type=int,default=24);parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert args.epochs==protocol['training']['epochs'] and args.batch_size==protocol['training']['batch_objects']
    seed()
    train,val=Cache('train'),Cache('val')
    train_ids={e['object_id'] for e in train.entries};val_ids={e['object_id'] for e in val.entries}
    assert len(train_ids)==12105 and len(val_ids)==1867 and not train_ids&val_ids
    dev_ids=np.array([i for i,e in enumerate(val.entries) if e['partition'] in ['fit','tune']])
    assert len(dev_ids)==1499
    baseline=evaluate(None,val,dev_ids,'keep',policies=('keep',))[0]['keep']
    write_json(HERE/'development_baseline.json',baseline)
    for variant in (['A','B','C'] if args.variant=='all' else [args.variant]):
        train_one(variant,train,val,dev_ids,baseline,args)
    if all((HERE/'models'/v/'complete.json').exists() for v in ['A','B','C']):
        infos=[json.loads((HERE/'models'/v/'complete.json').read_text()) for v in ['A','B','C']]
        chosen=max(infos,key=lambda info:(*selection_key(info['development']),-ord(info['variant'])))
        write_json(HERE/'locked_models.json',dict(locked_before_test=True,protocol_sha256=sha(HERE/'protocol.json'),models=[dict(variant=i['variant'],checkpoint=i['checkpoint'],sha256=i['checkpoint_sha256'],selected_epoch=i['selected_epoch']) for i in infos],
            selected_variant=chosen['variant'],selection_data='1499 development objects only',
            all_completed=True,audit_used_for_selection=False,test_used_for_selection=False))
        print('All models locked; selected on development: '+chosen['variant'],flush=True)


if __name__=='__main__':main()
