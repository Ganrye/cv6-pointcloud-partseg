"""Pre-fit checks: gradient, threshold arithmetic, feature labels and split isolation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from run_acceptance import load_objects,logistic_objective,labels_for_object,threshold_curve,object_metrics,masks,THRESHOLDS
HERE=Path(__file__).resolve().parent
rng=np.random.RandomState(1)
x=rng.normal(size=(7,5));y=rng.randint(0,2,size=(7,4));theta=rng.normal(size=24)*.1
loss,grad=logistic_objective(theta,x,y,.001)
for i in range(len(theta)):
    eps=1e-6;plus=theta.copy();minus=theta.copy();plus[i]+=eps;minus[i]-=eps
    numerical=(logistic_objective(plus,x,y,.001)[0]-logistic_objective(minus,x,y,.001)[0])/(2*eps)
    assert abs(numerical-grad[i])<1e-7
meta,objects=load_objects(HERE/'cache')
ids={s:{o['object_id'] for o in objects if o['partition']==s} for s in ('fit','tune','audit')}
assert not(ids['fit']&ids['tune'] or ids['fit']&ids['audit'] or ids['tune']&ids['audit'])
group=[o for o in objects if o['partition']=='fit'][:5]
for o in group:
    n=len(o['eligible_idx']);o['error_score']=rng.uniform(-1,1,size=n)
    o['gain_score']=rng.uniform(-1,1,size=n)
    targets=labels_for_object(o)
    assert (targets[:,0]+targets[:,1]==1).all()
    assert (targets[:,2]+targets[:,3]<=1).all()
_,curve,_=threshold_curve(group,'gain')
for k in [0,75,100,135,200,201]:
    values=[object_metrics(o,masks(o,'gain',THRESHOLDS[k])) for o in group]
    brute=np.mean([v[0]['instance_iou'] for v in values])
    small=[p['iou'] for v,parts in values for p in parts if p['small']]
    assert abs(brute-curve[k]['tune_instance_miou'])<1e-12
    if small:assert abs(np.mean(small)-curve[k]['tune_small_mean_iou'])<1e-12
    assert sum(v['changed'] for v,parts in values)==curve[k]['tune_changed']
for o in group:
    assert object_metrics(o,masks(o,'all'))[0]['changed']==len(o['eligible_idx'])
    assert object_metrics(o,masks(o,'keep'))[0]['changed']==0
result=dict(scope='pre-fit arithmetic and data checks; no gate performance evaluation',
    gradient_checked=True,threshold_curve_matches_brute_force=True,split_objects={s:len(v) for s,v in ids.items()},
    category_count=len({o['category'] for o in objects}),objects=len(objects),all_passed=True)
(HERE/'pre_fit_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result))
