"""Independent confusion-matrix verification and absorption / size diagnostics."""
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('REFINER_SOURCE',str(ROOT.parent/'light_refiner_20261118')))
MULTI=ROOT.parent/'light_refiner_multiseed_20261118'
spec=importlib.util.spec_from_file_location('independent_confusion',SOURCE/'verify_experiment.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
check_object=module.check_object

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    path=Path(path)
    if not path.exists():path=path.with_suffix(path.suffix+'.gz')
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));lock=json.loads((ROOT/'locked_models.json').read_text(encoding='utf-8'))
    decision=json.loads((ROOT/'development_decision.json').read_text(encoding='utf-8'))
    assert lock['protocol_sha256']==sha(ROOT/'protocol.json') and lock['decision_sha256']==sha(ROOT/'development_decision.json')
    assert decision['protocol_sha256']==lock['protocol_sha256']
    assert sha(p['backbone'])==p['backbone_sha256']
    assert sha(SOURCE/'protocol.json')==p['source_protocol_sha256'] and sha(MULTI/'protocol.json')==p['multiseed_protocol_sha256']
    for f,h in p['source_implementation'].items():assert sha(SOURCE/f)==h
    for f,h in p['implementation'].items():assert sha(ROOT/f)==h
    oldlock=json.loads((MULTI/'locked_models.json').read_text(encoding='utf-8'))
    for m in lock['models']:
        path=Path(m['checkpoint']) if m['reused'] else ROOT/m['checkpoint']
        assert sha(path)==m['sha256'] and m['parameters']==25490 and m['epoch']==24
        if m['reused']:
            old=next(i for i in oldlock['models'] if i['seed']==m['seed']);assert m['sha256']==old['checkpoint_sha256'] and m['coefficient']==0
        else:
            rows=read(path.parent/'training_curve.csv');assert [int(r['epoch']) for r in rows]==list(range(1,25))
            assert all(float(r['coefficient'])==m['coefficient'] and int(r['seed'])==m['seed'] for r in rows)
    memberships=[]
    for split in ['train','val','test']:
        path=SOURCE/'feature_cache'/split/'manifest.json';assert sha(path)==p['cache_manifests'][split]
        memberships.append({e['object_id'] for e in json.loads(path.read_text(encoding='utf-8'))['objects']})
    assert list(map(len,memberships))==[12105,1867,2874] and all(not memberships[i]&memberships[j] for i,j in [(0,1),(0,2),(1,2)])
    ce=decision['development'][0];eligible=[]
    for r in decision['development'][1:]:
        if r['small_mean_iou']-ce['small_mean_iou']>=.01 and r['instance_miou']-ce['instance_miou']>=-.002 and r['class_miou']-ce['class_miou']>=-.005 and r['small_precision']-ce['small_precision']>=-.02:eligible.append(r)
    chosen=max(eligible,key=lambda r:(r['small_mean_iou'],r['instance_miou'],-r['coefficient'])) if eligible else None
    assert decision['replicate']==bool(chosen) and decision['selected_coefficient']==(chosen['coefficient'] if chosen else None)
    expected={(42,c) for c in p['coefficients']}
    if chosen:expected|={(s,c) for s in p['additional_seeds'] for c in [0.,chosen['coefficient']]}
    assert {(m['seed'],m['coefficient']) for m in lock['models']}==expected
    key=lambda r:(r['split'],r['name'],r['policy'])
    summary={key(r):r for r in read(ROOT/'evaluation_summary.csv')}
    objects={(*key(r),r['object_id']):r for r in read(ROOT/'evaluation_per_object.csv')}
    partrows={(*key(r),r['object_id'],int(r['part'])):r for r in read(ROOT/'evaluation_per_object_part.csv')}
    category={(*key(r),r['category']):r for r in read(ROOT/'evaluation_category.csv')}
    accumulated=defaultdict(list);absorption=[];bins=defaultdict(list);stages=[];verified_parts=0;verified_objects=0
    configs=[('original','keep')]+[(m['name'],policy) for m in lock['models'] for policy in ['raw','confidence']]
    for split in ['development','audit','test']:
        folder=SOURCE/'feature_cache'/('test' if split=='test' else 'val');meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        gt=np.load(folder/'truth.npy',mmap_mode='r');first=np.load(folder/'first.npy',mmap_mode='r');legal=np.load(folder/'allowed.npy',mmap_mode='r')
        candidate=np.load(folder/'candidate_idx.npy',mmap_mode='r');prob=np.load(folder/'prob.npy',mmap_mode='r')
        ids=np.array([i for i,e in enumerate(meta['objects']) if split=='test' or (e['partition'] in ['fit','tune'] if split=='development' else e['partition']=='audit')])
        for name,policy in configs:
            path=ROOT/'predictions'/f'{split}_{name}_{policy}_labels.npz';assert path.stat().st_mtime>=(ROOT/'locked_models.json').stat().st_mtime
            with np.load(path) as a:assert np.array_equal(a['ids'],ids);pred=a['labels']
            assert pred.shape==(len(ids),2048)
            if name!='original':
                m=next(m for m in lock['models'] if m['name']==name)
                with np.load(ROOT/'predictions'/f'{split}_{name}.npz') as a:
                    assert str(a['checkpoint_sha256'])==m['sha256'] and np.array_equal(a['ids'],ids);proposal=a['proposal'];confidence=a['confidence']
            absorb=dict(split=split,name=name,policy=policy,small_gt_points=0,small_wrong_points=0,wrong_to_larger=0,wrong_to_largest=0,
                small_instances=0,small_no_correct_GT_point=0,small_no_predicted_label=0,GT_absent_instances=0,absent_predicted_instances=0,absent_predicted_points=0)
            stage=dict(split=split,name=name,policy=policy,small_initial_wrong=0,not_selected=0,proposal_wrong=0,correct_proposal_rejected=0,recovered=0)
            for j,i in enumerate(ids):
                g=gt[i];f=first[i];z=pred[j];allowed=legal[i];allowed=allowed[allowed>=0];e=meta['objects'][i];idx=np.array(candidate[i],int)
                assert len(np.unique(idx))==409
                assert np.array_equal(idx,np.argsort(np.asarray(prob[i]).max(-1),kind='stable')[:409])
                expected_z=f.copy()
                if name!='original':
                    take=np.ones(409,bool) if policy=='raw' else confidence[j]>=np.asarray(prob[i,idx]).max(-1)
                    expected_z[idx[take]]=proposal[j,take]
                assert np.array_equal(z,expected_z) and np.isin(z,allowed).all()
                stats=check_object(g,f,z,allowed);counts=np.bincount(g,minlength=50);predcounts=np.bincount(z,minlength=50)
                if name!='original':
                    smallwrong=(counts[g]<=102)&(f!=g)
                    selected=np.zeros(2048,bool);selected[idx]=True
                    wrong_selected=smallwrong[idx];correct_proposal=proposal[j]==g[idx]
                    stage['small_initial_wrong']+=int(smallwrong.sum());stage['not_selected']+=int((smallwrong&~selected).sum())
                    stage['proposal_wrong']+=int((wrong_selected&~correct_proposal).sum())
                    stage['correct_proposal_rejected']+=int((wrong_selected&correct_proposal&~take).sum())
                    stage['recovered']+=int((wrong_selected&correct_proposal&take).sum())
                row=objects[split,name,policy,e['object_id']]
                for k in ['changed','wrong_to_right','right_to_wrong']:assert int(row[k])==stats[k]
                assert abs(float(row['instance_iou'])-stats['instance_iou'])<1e-12
                accumulated[split,name,policy].append((e['category'],stats));verified_objects+=1
                for part in allowed:
                    n=int(counts[part]);tp=int(((g==part)&(z==part)).sum());fp=int(predcounts[part]-tp);union=n+fp;iou=tp/union if union else 1.
                    r=partrows[split,name,policy,e['object_id'],int(part)]
                    assert int(r['gt'])==n and int(r['tp'])==tp and int(r['fp'])==fp and abs(float(r['iou'])-iou)<1e-12
                    verified_parts+=1
                    if n:
                        label='1-32' if n<=32 else '33-64' if n<=64 else '65-102' if n<=102 else '103-256' if n<=256 else '>256'
                        bins[split,name,policy,label].append((n,tp,fp,iou,int(predcounts[part])))
                    else:
                        absorb['GT_absent_instances']+=1;absorb['absent_predicted_instances']+=int(predcounts[part]>0);absorb['absent_predicted_points']+=int(predcounts[part])
                    if 0<n<=102:
                        wrong=(g==part)&(z!=part);absorb['small_gt_points']+=n;absorb['small_instances']+=1;absorb['small_wrong_points']+=int(wrong.sum())
                        absorb['wrong_to_larger']+=int((wrong&(counts[z]>n)).sum());absorb['wrong_to_largest']+=int((wrong&(counts[z]==counts[allowed].max())).sum())
                        absorb['small_no_correct_GT_point']+=int(tp==0);absorb['small_no_predicted_label']+=int(predcounts[part]==0)
            absorption.append(absorb)
            if name!='original':
                assert stage['small_initial_wrong']==sum(stage[k] for k in ['not_selected','proposal_wrong','correct_proposal_rejected','recovered'])
                stages.append(stage)
    def verify_summary(row,rows):
        cats={c for c,r in rows};assert int(row['objects'])==len(rows)
        assert abs(float(row['instance_miou'])-np.mean([r['instance_iou'] for c,r in rows]))<1e-12
        assert abs(float(row['class_miou'])-np.mean([np.mean([r['instance_iou'] for c,r in rows if c==cat]) for cat in cats]))<1e-12
        sums={k:sum(r[k] for c,r in rows) for k in rows[0][1] if k!='instance_iou'}
        for k,v in sums.items():
            if k!='small_iou_sum':assert int(row[k])==v
        if sums['small_instances']:
            assert abs(float(row['small_mean_iou'])-sums['small_iou_sum']/sums['small_instances'])<1e-12
            assert abs(float(row['small_recall'])-sums['small_tp']/sums['small_gt_points'])<1e-12
            denominator=sums['small_tp']+sums['small_fp']
            if denominator:assert abs(float(row['small_precision'])-sums['small_tp']/denominator)<1e-12
        assert int(row['net_fixed'])==sums['wrong_to_right']-sums['right_to_wrong']
    for key0,rows in accumulated.items():
        verify_summary(summary[key0],rows)
        for cat in {c for c,r in rows}:verify_summary(category[*key0,cat],[r for r in rows if r[0]==cat])
    for r in decision['development']:
        row=summary['development',r['name'],'confidence']
        for k in ['small_mean_iou','instance_miou','class_miou','small_precision']:assert abs(float(row[k])-r[k])<1e-12
    old={(r['split'],int(r['seed']),r['policy']):r for r in read(MULTI/'evaluation_summary.csv')}
    for split in ['development','audit','test']:
        for name,policy in configs:
            if name=='original':previous=old[split,-1,'keep']
            else:
                m=next(m for m in lock['models'] if m['name']==name)
                if not m['reused']:continue
                previous=old[split,m['seed'],policy]
            for k in ['instance_miou','class_miou','small_mean_iou','small_fp','wrong_to_right','right_to_wrong']:assert abs(float(summary[split,name,policy][k])-float(previous[k]))<1e-12
    write_csv(ROOT/'small_part_absorption.csv',absorption)
    write_csv(ROOT/'small_part_stages.csv',stages)
    write_csv(ROOT/'point_count_bins.csv',[dict(split=s,name=n,policy=p0,point_bin=b,instances=len(rs),mean_iou=np.mean([r[3] for r in rs]),
        gt_points=sum(r[0] for r in rs),tp=sum(r[1] for r in rs),fp=sum(r[2] for r in rs),no_correct_GT_point=sum(r[1]==0 for r in rs)) for (s,n,p0,b),rs in bins.items()])
    result=dict(all_passed=True,summary_rows=len(summary),category_rows=len(category),object_rows_checked=verified_objects,part_rows_checked=verified_parts,
        independent_confusion_matrix_metrics=True,source_backbone_unchanged=True,all_model_and_code_hashes_match=True,development_only_coefficient_selection=True,
        replication_rule_verified=True,split_ids_disjoint=True,all_predictions_legal=True,candidate_selection_and_confidence_rule_verified=True,
        no_changes_outside_candidates=True,all_reused_B_baselines_reproduced=True)
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
