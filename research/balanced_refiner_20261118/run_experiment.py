"""Matched B weighted CE + full-object Dice, fixed epochs, dev-only replication."""
import json
import time
import numpy as np
import torch
from study import *

def protocol():
    source=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    value=dict(date='2026-11-18',variant='B',parameters=25490,coefficients=[0.,.1,.3],initial_seed=42,additional_seeds=[7,123],
        epochs=24,batch_objects=32,optimizer='AdamW',learning_rate=.001,weight_decay=.0001,cosine_min_lr=.0001,clip_norm=5.,
        checkpoint_rule='fixed epoch 24; no epoch selection',candidate_rule='unchanged lowest legal confidence 409/2048',
        primary_policy='confidence',confidence_rule='new legal max probability >= initial legal max probability',
        loss='existing weighted CE (1+2*first_wrong+GTsmall) + lambda * full-object GT-present part-macro soft Dice',
        dice=dict(epsilon=1e-6,average='mean over GT-present legal parts, then over objects',
            construction='replace only candidate legal probabilities in detached full first probabilities; no hard confidence gate in loss'),
        reuse='existing matched final B heads for lambda=0; lambda-zero loss and gradient checked before training',
        shuffle='RandomState(seed*1000+epoch)',
        replication=dict(small_gain_min=.01,instance_gain_min=-.002,class_gain_min=-.005,small_precision_gain_min=-.02,
            rank='small IoU, Instance mIoU, smaller coefficient; development confidence only'),
        backbone=source['backbone'],backbone_sha256=source['backbone_sha256'],
        source_protocol_sha256=sha(SOURCE/'protocol.json'),multiseed_protocol_sha256=sha(MULTI/'protocol.json'),
        source_implementation={f:sha(SOURCE/f) for f in ['study_common.py','refiner_models.py']},
        implementation={f:sha(ROOT/f) for f in ['study.py','run_experiment.py','preflight.py']},
        cache_manifests={s:sha(SOURCE/'feature_cache'/s/'manifest.json') for s in ['train','val','test']},
        limitations=['previously viewed test; not blind holdout','fixed backbone and sampled data; head seeds only',
            'old B confidence recipe was secondary in original study; now explicitly fixed for this follow-up',
            'no corrections outside candidates; absent GT parts excluded from Dice but penalized by CE'])
    path=ROOT/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==value
    else:write_json(path,value)
    return value

def train_one(c,s,train):
    name=name_for(c,s);folder=ROOT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        info=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        assert info['protocol_sha256']==sha(ROOT/'protocol.json') and sha(ROOT/info['checkpoint'])==info['sha256']
        return info
    seed(s);torch.cuda.reset_peak_memory_stats();model=Refiner('B').cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=24,eta_min=.0001)
    start=1;log=[];elapsed=0.
    if (folder/'last.pth').exists():
        ck=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==sha(ROOT/'protocol.json')
        model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        for state in opt.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cuda()
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        start=ck['epoch']+1;log=ck['log'];elapsed=ck['elapsed']
    begin=time.perf_counter()
    for epoch in range(start,25):
        model.train();t=time.perf_counter();tot=np.zeros(3);order=np.random.RandomState(s*1000+epoch).permutation(len(train));lr=opt.param_groups[0]['lr']
        for st in range(0,len(order),32):
            ix=order[st:st+32];d=batch(train,ix,'B');extra=dice_data(train,ix)
            opt.zero_grad(set_to_none=True);loss,ce,dice=losses(forward_batch(model,d),d,extra,c)
            assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert torch.isfinite(norm)
            opt.step();tot+=np.array([float(x.detach()) for x in [loss,ce,dice]])*len(ix)
        scheduler.step();row=dict(coefficient=c,seed=s,epoch=epoch,loss=tot[0]/len(train),ce=tot[1]/len(train),dice=tot[2]/len(train),learning_rate=lr,seconds=time.perf_counter()-t)
        log.append(row);write_csv(folder/'training_curve.csv',log)
        torch.save(dict(epoch=epoch,state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),log=log,elapsed=elapsed+time.perf_counter()-begin,
            protocol_sha256=sha(ROOT/'protocol.json')),folder/'last.pth')
        print(f'{name} epoch {epoch:02d}/24 CE={row["ce"]:.5f} Dice={row["dice"]:.5f} {row["seconds"]:.1f}s',flush=True)
    torch.save(dict(variant='B',coefficient=c,seed=s,epoch=24,state_dict=model.state_dict(),protocol_sha256=sha(ROOT/'protocol.json')),folder/'final_epoch.pth')
    info=dict(name=name,coefficient=c,seed=s,reused=False,checkpoint=str((folder/'final_epoch.pth').relative_to(ROOT)),sha256=sha(folder/'final_epoch.pth'),
        protocol_sha256=sha(ROOT/'protocol.json'),parameters=25490,epoch=24,elapsed=elapsed+time.perf_counter()-begin,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
    write_json(folder/'complete.json',info);return info

def main():
    p=protocol();from preflight import run
    if not (ROOT/'preflight.json').exists():run()
    assert json.loads((ROOT/'preflight.json').read_text(encoding='utf-8'))['all_passed']
    train=Cache('train');assert len(train)==12105
    infos=[baseline(42)]+[train_one(c,42,train) for c in [.1,.3]]
    val=Cache('val');ids=np.array([i for i,e in enumerate(val.entries) if e['partition'] in ['fit','tune']]);assert len(ids)==1499
    rows=[]
    for info in infos:
        stats,_=evaluate(info,val,ids,'development','confidence')
        rows.append(dict(name=info['name'],coefficient=info['coefficient'],**stats))
        print('development',info['name'],stats['instance_miou'],stats['small_mean_iou'],flush=True)
    ce=rows[0];eligible=[r for r in rows[1:] if r['small_mean_iou']-ce['small_mean_iou']>=.01 and r['instance_miou']-ce['instance_miou']>=-.002 and r['class_miou']-ce['class_miou']>=-.005 and r['small_precision']-ce['small_precision']>=-.02]
    chosen=max(eligible,key=lambda r:(r['small_mean_iou'],r['instance_miou'],-r['coefficient'])) if eligible else None
    decision=dict(protocol_sha256=sha(ROOT/'protocol.json'),development=rows,selected_coefficient=chosen['coefficient'] if chosen else None,replicate=bool(chosen))
    path=ROOT/'development_decision.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==decision
    else:write_json(path,decision)
    if chosen:
        for s in [7,123]:infos.extend([baseline(s),train_one(chosen['coefficient'],s,train)])
    lock=dict(protocol_sha256=sha(ROOT/'protocol.json'),decision_sha256=sha(path),models=infos,all_new_models_fixed_before_audit_and_test=True)
    lockpath=ROOT/'locked_models.json'
    if lockpath.exists():assert json.loads(lockpath.read_text(encoding='utf-8'))==lock
    else:write_json(lockpath,lock)
    summaries=[];objects=[];parts=[];categories=[]
    test=Cache('test')
    for split,cache,ix in [('development',val,ids),('audit',val,np.array([i for i,e in enumerate(val.entries) if e['partition']=='audit'])),('test',test,np.arange(len(test)))]:
        for info,policy in [(None,'keep')]+[(info,policy) for info in infos for policy in ['raw','confidence']]:
            stats,results=evaluate(info,cache,ix,split,policy,True);name='original' if info is None else info['name'];prefix=dict(split=split,name=name,policy=policy)
            summaries.append(dict(**prefix,**stats))
            for o,prs in results:
                objects.append(dict(**prefix,**o));parts.extend(dict(**prefix,**r) for r in prs)
            for cat in sorted({o['category'] for o,prs in results}):categories.append(dict(**prefix,category=cat,**summarize([r for r in results if r[0]['category']==cat])))
            print(split,name,policy,f'Inst={stats["instance_miou"]*100:.4f} small={stats["small_mean_iou"]*100:.4f}',flush=True)
    for file,rows in [('evaluation_summary.csv',summaries),('evaluation_per_object.csv',objects),('evaluation_per_object_part.csv',parts),('evaluation_category.csv',categories)]:write_csv(ROOT/file,rows)
    write_json(ROOT/'complete.json',dict(complete=True,locked_models_sha256=sha(lockpath),summary_rows=len(summaries)))

if __name__=='__main__':main()
