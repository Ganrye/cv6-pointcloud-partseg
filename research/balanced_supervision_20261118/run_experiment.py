"""Fixed 24 epochs; select Dice coefficient on development, conditionally replicate."""
import argparse
import json
import time
import numpy as np
import torch
from study import ROOT,SOURCE,Cache,Classifier,data_batch,losses,seed,sha,write_json,write_csv,evaluate,name_for

def train_one(coefficient,training_seed,train):
    name=name_for(coefficient,training_seed);folder=ROOT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    protocol_hash=sha(ROOT/'protocol.json')
    if (folder/'complete.json').exists():
        info=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        assert info['protocol_sha256']==protocol_hash and sha(ROOT/info['checkpoint'])==info['sha256']
        return info
    seed(training_seed);torch.cuda.reset_peak_memory_stats();model=Classifier().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=24,eta_min=.00001)
    log=[];first_epoch=1;elapsed=0.
    if (folder/'last.pth').exists():
        ck=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==protocol_hash and ck['coefficient']==coefficient and ck['seed']==training_seed
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cuda()
        log=ck['log'];first_epoch=ck['epoch']+1;elapsed=ck['elapsed']
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    started=time.perf_counter()
    for epoch in range(first_epoch,25):
        model.train();t=time.perf_counter();sums=np.zeros(3);order=np.random.RandomState(training_seed*1000+epoch).permutation(len(train))
        lr=float(optimizer.param_groups[0]['lr'])
        for st in range(0,len(order),32):
            ix=order[st:st+32];d=data_batch(train,ix)
            optimizer.zero_grad(set_to_none=True)
            loss,ce,dice=losses(model(d['features']),d['truth'],d['allowed'],coefficient)
            assert torch.isfinite(loss)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            assert torch.isfinite(norm)
            optimizer.step();sums+=np.array([float(x.detach()) for x in [loss,ce,dice]])*len(ix)
        scheduler.step();averages=sums/len(train)
        log.append(dict(epoch=epoch,seed=training_seed,coefficient=coefficient,loss=averages[0],ce=averages[1],dice=averages[2],learning_rate=lr,seconds=time.perf_counter()-t))
        write_csv(folder/'training_curve.csv',log)
        torch.save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
            log=log,elapsed=elapsed+time.perf_counter()-started,seed=training_seed,coefficient=coefficient,
            protocol_sha256=protocol_hash,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),folder/'last.pth')
        print(f'{name} epoch {epoch:02d}/24 CE={averages[1]:.5f} Dice={averages[2]:.5f} {time.perf_counter()-t:.1f}s',flush=True)
    torch.save(dict(state_dict=model.state_dict(),seed=training_seed,coefficient=coefficient,epoch=24,protocol_sha256=protocol_hash),folder/'final_epoch.pth')
    info=dict(name=name,coefficient=coefficient,seed=training_seed,epoch=24,parameters=sum(p.numel() for p in model.parameters()),
        checkpoint=str((folder/'final_epoch.pth').relative_to(ROOT)),sha256=sha(folder/'final_epoch.pth'),protocol_sha256=protocol_hash,
        seconds=elapsed+time.perf_counter()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
    write_json(folder/'complete.json',info);return info

def load_head(info):
    assert sha(ROOT/info['checkpoint'])==info['sha256']
    model=Classifier().cuda();model.load_state_dict(torch.load(ROOT/info['checkpoint'],map_location='cpu',weights_only=False)['state_dict'])
    return model

def run():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    for name,h in p['implementation'].items():assert sha(ROOT/name)==h
    assert json.loads((ROOT/'preflight.json').read_text(encoding='utf-8'))['all_passed']
    train,val=Cache('train',SOURCE/'feature_cache'),Cache('val',SOURCE/'feature_cache')
    dev_ids=np.array([i for i,e in enumerate(val.entries) if e['partition'] in ['fit','tune']]);assert len(dev_ids)==1499
    infos=[train_one(c,42,train) for c in p['coefficients']]
    dev=[]
    for info in infos:
        stats,_=evaluate(load_head(info),val,dev_ids)
        dev.append(dict(name=info['name'],coefficient=info['coefficient'],**stats))
        print(f'development {info["name"]}: '+json.dumps(stats),flush=True)
    ce=next(r for r in dev if r['coefficient']==0)
    eligible=[r for r in dev if r['coefficient']>0 and r['small_mean_iou']>=ce['small_mean_iou']+.01
        and r['instance_miou']>=ce['instance_miou']-.002 and r['class_miou']>=ce['class_miou']-.005
        and r['small_precision']>=ce['small_precision']-.02]
    chosen=max(eligible,key=lambda r:(r['small_mean_iou'],r['instance_miou'],-r['coefficient'])) if eligible else None
    decision=dict(protocol_sha256=sha(ROOT/'protocol.json'),development=dev,replicate=chosen is not None,
        selected_coefficient=None if chosen is None else chosen['coefficient'],selection_uses='1499 development objects only',
        rule=p['replication_rule'],test_used_for_decision=False,audit_used_for_decision=False)
    write_json(ROOT/'development_decision.json',decision)
    if chosen is not None:
        for s in p['additional_seeds']:
            for c in [0.,chosen['coefficient']]:infos.append(train_one(c,s,train))
    lock=dict(protocol_sha256=sha(ROOT/'protocol.json'),models=infos,decision_sha256=sha(ROOT/'development_decision.json'),
        selected_coefficient=decision['selected_coefficient'],all_models_fixed_before_audit_test=True)
    lockpath=ROOT/'locked_models.json'
    if lockpath.exists():assert json.loads(lockpath.read_text(encoding='utf-8'))==lock
    else:write_json(lockpath,lock)
    test=Cache('test',SOURCE/'feature_cache');summaries=[];objects=[];parts=[];categories=[]
    for split,cache,ids in [('development',val,dev_ids),('audit',val,np.array([i for i,e in enumerate(val.entries) if e['partition']=='audit'])),('test',test,np.arange(len(test)))]:
        variants=[('original',None),('cache_initial',Classifier().cuda())]+[(i['name'],load_head(i)) for i in infos]
        for name,model in variants:
            stats,rows=evaluate(model,cache,ids,ROOT/'predictions'/f'{split}_{name}.npz')
            summaries.append(dict(split=split,name=name,**stats))
            for obj,prs in rows:
                objects.append(dict(split=split,name=name,**obj));parts.extend(dict(split=split,name=name,**r) for r in prs)
            for cat in sorted({r[0]['category'] for r in rows}):
                categories.append(dict(split=split,name=name,category=cat,**__import__('study').summarize([r for r in rows if r[0]['category']==cat])))
            print(f'{split} {name}: Instance={stats["instance_miou"]*100:.4f} small={stats["small_mean_iou"]*100:.4f}',flush=True)
    write_csv(ROOT/'evaluation_summary.csv',summaries);write_csv(ROOT/'evaluation_per_object.csv',objects)
    write_csv(ROOT/'evaluation_per_object_part.csv',parts);write_csv(ROOT/'evaluation_category.csv',categories)
    write_json(ROOT/'complete.json',dict(complete=True,locked_models_sha256=sha(lockpath),summary_rows=len(summaries)))

if __name__=='__main__':run()
