"""Fit equal-capacity acceptance objectives, tune on tune objects, then audit once."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE=Path(__file__).resolve().parent
THRESHOLDS=np.r_[np.arange(-100,101)/100.,2.]

def write_csv(path,rows):
    if not rows:raise ValueError('Empty result table')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_objects(cache):
    meta=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    assert meta['schema']=='fixed-proposal-v1' and len(meta['objects'])==1867
    objects=[]
    for entry in meta['objects']:
        with np.load(cache/entry['file'],allow_pickle=False) as a:obj={k:a[k] for k in a.files}
        obj.update(entry)
        f,q,g,idx=obj['first'],obj['proposal'],obj['truth'],obj['candidate_idx'].astype(int)
        assert len(g)==2048 and len(idx)==409 and len(np.unique(idx))==409
        assert obj['features'].shape==(409,len(meta['feature_names']))
        assert all(np.isin(v,obj['allowed']).all() for v in (g,f,q))
        obj['eligible_local']=f[idx]!=q[idx]
        obj['eligible_idx']=idx[obj['eligible_local']]
        objects.append(obj)
    assert len({o['object_id'] for o in objects})==len(objects)
    assert {o['partition'] for o in objects}=={'fit','tune','audit'}
    return meta,objects

def labels_for_object(o):
    idx=o['eligible_idx'];f=o['first'][idx];q=o['proposal'][idx];g=o['truth'][idx]
    wrong=f!=g;benefit=wrong&(q==g);harm=(~wrong)&(q!=g)
    # Equal capacity: two linear logits for each objective. Wrong/wrong is neutral
    # for modification utility but positive in the initial-error objective.
    return np.column_stack([wrong,~wrong,benefit,harm]).astype(float)

def logistic_objective(theta,x,y,lam):
    d=x.shape[1];w=theta[:d*4].reshape(d,4);b=theta[d*4:]
    z=x@w+b;n=len(x)
    loss=np.mean(np.logaddexp(0,z)-y*z)+.5*lam*np.sum(w*w)/4
    residual=(expit(z)-y)/(n*4)
    gradw=x.T@residual+lam*w/4;gradb=residual.sum(0)
    return float(loss),np.r_[gradw.ravel(),gradb]

def fit_gates(objects):
    train=[o for o in objects if o['partition']=='fit']
    x=np.concatenate([o['features'][o['eligible_local']] for o in train]).astype(np.float64)
    y=np.concatenate([labels_for_object(o) for o in train])
    assert len(x)>0 and np.isfinite(x).all()
    mean=x.mean(0);scale=np.maximum(x.std(0),.1);x=(x-mean)/scale
    initial=np.zeros((x.shape[1]+1)*4)
    started=time.perf_counter()
    result=minimize(logistic_objective,initial,args=(x,y,.001),method='L-BFGS-B',jac=True,
        options=dict(maxiter=120,maxls=30,ftol=1e-10,gtol=1e-6))
    d=x.shape[1];w=result.x[:d*4].reshape(d,4);b=result.x[d*4:]
    if not np.isfinite(result.fun):raise ValueError('Nonfinite gate fit')
    np.savez_compressed(HERE/'fitted_gates.npz',mean=mean,scale=scale,weight=w,bias=b)
    info=dict(fit_objects=len(train),fit_eligible_points=len(x),feature_dim=d,
        parameters_per_objective=2*(d+1),positive_target_counts=y.sum(0).astype(int).tolist(),
        optimizer='SciPy L-BFGS-B',success=bool(result.success),message=str(result.message),
        iterations=int(result.nit),loss=float(result.fun),initial_loss=float(np.log(2)),
        max_abs_gradient=float(np.max(np.abs(result.jac))),seconds=time.perf_counter()-started)
    for o in objects:
        features=o['features'][o['eligible_local']].astype(np.float64)
        probabilities=expit(((features-mean)/scale)@w+b)
        o['error_score']=probabilities[:,0]-probabilities[:,1]
        o['gain_score']=probabilities[:,2]-probabilities[:,3]
        o['gate_probabilities']=probabilities
    print('Fitted gates: '+json.dumps(info),flush=True)
    return info

def masks(o,policy,threshold=0.):
    m=len(o['eligible_idx'])
    if policy=='keep':return np.zeros(m,bool)
    if policy=='all':return np.ones(m,bool)
    if policy=='confidence':
        idx=o['eligible_idx'];return o['proposal_prob'][idx].max(-1)>=o['first_prob'][idx].max(-1)
    if policy=='oracle':
        idx=o['eligible_idx'];return (o['first'][idx]!=o['truth'][idx])&(o['proposal'][idx]==o['truth'][idx])
    if policy in ('error','gain'):return o[policy+'_score']>threshold
    raise ValueError(policy)

def object_metrics(o,accept):
    idx=o['eligible_idx'];f=o['first'];g=o['truth'];q=o['proposal'];z=f.copy();z[idx[accept]]=q[idx[accept]]
    return prediction_metrics(o,z)

def prediction_metrics(o,z):
    g=o['truth'];f=o['first'];idx=o['eligible_idx'];q=o['proposal']
    partrows=[]
    for part in o['allowed']:
        gt=int(np.sum(g==part));pc=int(np.sum(z==part));tp=int(np.sum((g==part)&(z==part)))
        union=gt+pc-tp
        partrows.append(dict(part=int(part),gt=gt,predicted=pc,tp=tp,fp=pc-tp,iou=tp/union if union else 1.,small=0<gt<=102))
    largest=max(p['gt'] for p in partrows)
    w2r=int(np.sum((f!=g)&(z==g)));r2w=int(np.sum((f==g)&(z!=g)))
    row=dict(object_id=o['object_id'],category=o['category'],partition=o['partition'],
        points=len(g),first_wrong=int(np.sum(f!=g)),correct=int(np.sum(z==g)),instance_iou=float(np.mean([p['iou'] for p in partrows])),
        candidate_points=409,eligible_points=len(idx),selected_first_wrong=int(np.sum(f[o['candidate_idx']]!=g[o['candidate_idx']])),
        changed=int(np.sum(z!=f)),wrong_to_right=w2r,right_to_wrong=r2w,net_fixed=w2r-r2w,
        beneficial_proposals=int(np.sum((f[idx]!=g[idx])&(q[idx]==g[idx]))),
        harmful_proposals=int(np.sum((f[idx]==g[idx])&(q[idx]!=g[idx]))),
        neutral_wrong_proposals=int(np.sum((f[idx]!=g[idx])&(q[idx]!=g[idx]))),
        largest_iou=float(np.mean([p['iou'] for p in partrows if p['gt']==largest])))
    return row,partrows

def summarize(results,strategy,partition):
    obj=[r for r,parts in results];parts=[dict(p,object_id=r['object_id'],category=r['category']) for r,prs in results for p in prs]
    small=[p for p in parts if p['small']];cats=sorted({r['category'] for r in obj})
    totals={k:sum(r[k] for r in obj) for k in ['points','first_wrong','correct','candidate_points','eligible_points','selected_first_wrong','changed','wrong_to_right','right_to_wrong','net_fixed','beneficial_proposals','harmful_proposals','neutral_wrong_proposals']}
    small_tp=sum(p['tp'] for p in small);small_gt=sum(p['gt'] for p in small);small_pred=sum(p['predicted'] for p in small)
    row=dict(strategy=strategy,partition=partition,objects=len(obj),instance_miou=float(np.mean([r['instance_iou'] for r in obj])),
        class_miou=float(np.mean([np.mean([r['instance_iou'] for r in obj if r['category']==c]) for c in cats])),
        accuracy=totals['correct']/totals['points'],**totals,
        small_instances=len(small),small_objects=len({p['object_id'] for p in small}),
        small_mean_iou=float(np.mean([p['iou'] for p in small])) if small else None,
        small_micro_recall=small_tp/small_gt if small_gt else None,
        small_micro_precision=small_tp/small_pred if small_pred else None,
        small_gt_points=small_gt,small_correct_points=small_tp,small_false_positive=sum(p['fp'] for p in small),
        small_completely_unpredicted=sum(p['predicted']==0 for p in small),
        largest_mean_iou=float(np.mean([r['largest_iou'] for r in obj])))
    return row,obj,parts

def threshold_curve(objects,kind):
    """Vectorized exact part-IoU updates for every preregistered threshold."""
    t=len(THRESHOLDS);instances=np.zeros(t);small_sum=np.zeros(t);small_n=0;changed=np.zeros(t,dtype=np.int64)
    for o in objects:
        idx=o['eligible_idx'];a=o[kind+'_score'][None,:]>THRESHOLDS[:,None]
        f=o['first'];q=o['proposal'];g=o['truth'];pious=[]
        changed+=a.sum(-1)
        for part in o['allowed']:
            gt=np.sum(g==part);pred=np.sum(f==part);tp=np.sum((f==part)&(g==part))
            dp=(q[idx]==part).astype(int)-(f[idx]==part).astype(int)
            dt=dp*(g[idx]==part)
            tp_t=tp+a@dt;pred_t=pred+a@dp;union=gt+pred_t-tp_t
            values=np.divide(tp_t,union,out=np.ones(t),where=union!=0)
            pious.append(values)
            if 0<gt<=102:small_sum+=values;small_n+=1
        instances+=np.mean(pious,axis=0)
    instances/=len(objects);small=small_sum/small_n if small_n else np.full(t,np.nan)
    rows=[dict(objective=kind,threshold=float(th),tune_instance_miou=float(mi),tune_small_mean_iou=float(si),tune_changed=int(ch)) for th,mi,si,ch in zip(THRESHOLDS,instances,small,changed)]
    # Stable, predeclared tie-break: instance IoU, small IoU, fewer changes, higher threshold.
    best=max(range(t),key=lambda i:(round(instances[i],12),round(small[i],12) if np.isfinite(small[i]) else -1,-changed[i],THRESHOLDS[i]))
    return float(THRESHOLDS[best]),rows,rows[best]

def bootstrap_difference(base,other,seed=20261116):
    assert [x['object_id'] for x in base]==[x['object_id'] for x in other]
    delta=np.array([b['instance_iou']-a['instance_iou'] for a,b in zip(base,other)])
    rng=np.random.RandomState(seed);sample=rng.randint(0,len(delta),size=(2000,len(delta)))
    means=delta[sample].mean(1)
    return dict(mean_delta_pp=float(delta.mean()*100),ci95_low_pp=float(np.quantile(means,.025)*100),ci95_high_pp=float(np.quantile(means,.975)*100),resampling_unit='object',resamples=2000)

def save_trace(objects,kind,threshold):
    folder=HERE/'audit_traces'/kind;(folder/'objects').mkdir(parents=True,exist_ok=True);entries=[]
    for i,o in enumerate(objects):
        selected=np.zeros(2048,bool);selected[o['candidate_idx']]=True
        accepted=np.zeros(2048,bool);accepted[o['eligible_idx']]=masks(o,kind,threshold)
        proposal=o['first'].copy();proposal[selected]=o['proposal'][selected]
        final=np.where(accepted,proposal,o['first'])
        probabilities=np.full((2048,4),np.nan);probabilities[o['eligible_idx']]=o['gate_probabilities']
        file=f'objects/{i:04d}.npz'
        np.savez_compressed(folder/file,points=o['points'],truth=o['truth'],first=o['first'],proposal=proposal,
            selected=selected,accepted=accepted,final=final,gate_probabilities=probabilities)
        entries.append(dict(object_id=o['object_id'],category=o['category'],file=file))
    meta=json.loads((HERE/'cache/manifest.json').read_text())
    manifest=dict(schema='refine-trace-v1',split='val',checkpoint_sha256={s['name']:s['sha256'] for s in meta['sources']},
        sampling=meta['sampling'],scope='acceptance audit partition of validation',objective=kind,threshold=threshold,objects=entries)
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=HERE/'cache');args=parser.parse_args()
    protocol=json.loads((HERE/'protocol.json').read_text())
    meta,objects=load_objects(args.cache)
    assert meta['protocol_sha256']==hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()
    fit=fit_gates(objects)
    (HERE/'fit_log.json').write_text(json.dumps(fit,ensure_ascii=False,indent=2),encoding='utf-8')
    tune=[o for o in objects if o['partition']=='tune'];audit=[o for o in objects if o['partition']=='audit']
    choices={};curves=[]
    for kind in ('error','gain'):
        threshold,curve,best=threshold_curve(tune,kind);choices[kind]=dict(threshold=threshold,tune=best);curves+=curve
    write_csv(HERE/'threshold_curves.csv',curves)
    # Commit thresholds before evaluating the held-out acceptance audit objects.
    (HERE/'chosen_thresholds.json').write_text(json.dumps(choices,ensure_ascii=False,indent=2),encoding='utf-8')
    strategies=[('keep_first','keep',0),('accept_all_fixed_proposals','all',0),('confidence_gain','confidence',0),
        ('error_gate_default','error',0),('gain_gate_default','gain',0),
        ('error_gate_tuned','error',choices['error']['threshold']),('gain_gate_tuned','gain',choices['gain']['threshold']),
        ('gt_oracle_offline_only','oracle',0)]
    summary=[];allobjects=[];allparts=[];audit_by_strategy={}
    for partition,group in [('tune',tune),('audit',audit)]:
        for name,kind,threshold in strategies:
            results=[object_metrics(o,masks(o,kind,threshold)) for o in group]
            row,orr,pr=summarize(results,name,partition);row['threshold']=threshold
            summary.append(row)
            allobjects.extend(dict(strategy=name,**r) for r in orr)
            allparts.extend(dict(strategy=name,partition=partition,**p) for p in pr)
            if partition=='audit':audit_by_strategy[name]=orr
    write_csv(HERE/'strategy_summary.csv',summary)
    write_csv(HERE/'per_object.csv',allobjects);write_csv(HERE/'per_object_part.csv',allparts)
    category=[]
    for name in audit_by_strategy:
        for cat in sorted({o['category'] for o in audit}):
            rs=[r for r in audit_by_strategy[name] if r['category']==cat]
            category.append(dict(strategy=name,category=cat,objects=len(rs),instance_miou=float(np.mean([r['instance_iou'] for r in rs])),
                wrong_to_right=sum(r['wrong_to_right'] for r in rs),right_to_wrong=sum(r['right_to_wrong'] for r in rs)))
    write_csv(HERE/'audit_category_summary.csv',category)
    ci={name:bootstrap_difference(audit_by_strategy['keep_first'],rows) for name,rows in audit_by_strategy.items() if name!='keep_first'}
    ci['gain_tuned_minus_error_tuned']=bootstrap_difference(audit_by_strategy['error_gate_tuned'],audit_by_strategy['gain_gate_tuned'])
    (HERE/'audit_bootstrap.json').write_text(json.dumps(ci,ensure_ascii=False,indent=2),encoding='utf-8')
    for kind in ('error','gain'):save_trace(audit,kind,choices[kind]['threshold'])
    split_rows=[dict(object_id=o['object_id'],category=o['category'],partition=o['partition'],candidate_points=409,eligible_points=len(o['eligible_idx'])) for o in objects]
    write_csv(HERE/'object_partitions.csv',split_rows)
    print('Thresholds: '+json.dumps(choices),flush=True)
    print('Audit results: '+json.dumps([r for r in summary if r['partition']=='audit']),flush=True)

if __name__=='__main__':main()
