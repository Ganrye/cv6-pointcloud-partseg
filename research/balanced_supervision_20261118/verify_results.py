"""Independent label-based metrics, model selection audit and small-part diagnostics."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('NORMAL_REFINER_SOURCE',str(ROOT.parent/'normal_refiner_20261118')))
spec=importlib.util.spec_from_file_location('independent_confusion',ROOT.parent/'light_refiner_20261118/verify_experiment.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
check_object=module.check_object

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    lock=json.loads((ROOT/'locked_models.json').read_text(encoding='utf-8'))
    decision=json.loads((ROOT/'development_decision.json').read_text(encoding='utf-8'))
    assert lock['protocol_sha256']==sha(ROOT/'protocol.json') and lock['decision_sha256']==sha(ROOT/'development_decision.json')
    assert decision['protocol_sha256']==lock['protocol_sha256']
    assert sha(p['backbone'])==p['backbone_sha256']
    assert sha(SOURCE/'protocol.json')==p['source_protocol_sha256'] and sha(SOURCE/'study_common.py')==p['source_implementation_sha256']
    for file,h in p['implementation'].items():assert sha(ROOT/file)==h
    for m in lock['models']:
        assert sha(ROOT/m['checkpoint'])==m['sha256'] and m['parameters']==6450 and m['epoch']==24
        rows=read(ROOT/m['checkpoint'].replace('final_epoch.pth','training_curve.csv'))
        assert [int(r['epoch']) for r in rows]==list(range(1,25))
        assert all(float(r['coefficient'])==m['coefficient'] and int(r['seed'])==m['seed'] for r in rows)
    memberships=[]
    for split in ['train','val','test']:
        path=SOURCE/'feature_cache'/split/'manifest.json';assert sha(path)==p['cache_manifests'][split]
        memberships.append({e['object_id'] for e in json.loads(path.read_text(encoding='utf-8'))['objects']})
    assert list(map(len,memberships))==[12105,1867,2874]
    assert all(not memberships[i]&memberships[j] for i,j in [(0,1),(0,2),(1,2)])
    ce=next(r for r in decision['development'] if r['coefficient']==0)
    eligible=[]
    for r in decision['development']:
        if r['coefficient']>0 and r['small_mean_iou']-ce['small_mean_iou']>=.01 and r['instance_miou']-ce['instance_miou']>=-.002 and r['class_miou']-ce['class_miou']>=-.005 and r['small_precision']-ce['small_precision']>=-.02:eligible.append(r)
    chosen=max(eligible,key=lambda r:(r['small_mean_iou'],r['instance_miou'],-r['coefficient'])) if eligible else None
    assert decision['replicate']==bool(chosen)
    assert decision['selected_coefficient']==(chosen['coefficient'] if chosen else None)
    expected={(42,c) for c in p['coefficients']}
    if chosen:expected|={(s,c) for s in p['additional_seeds'] for c in [0.,chosen['coefficient']]}
    assert {(m['seed'],m['coefficient']) for m in lock['models']}==expected
    summary={(r['split'],r['name']):r for r in read(ROOT/'evaluation_summary.csv')}
    objects={(r['split'],r['name'],r['object_id']):r for r in read(ROOT/'evaluation_per_object.csv')}
    partrows={(r['split'],r['name'],r['object_id'],int(r['part'])):r for r in read(ROOT/'evaluation_per_object_part.csv')}
    category={(r['split'],r['name'],r['category']):r for r in read(ROOT/'evaluation_category.csv')}
    accumulated=defaultdict(list);absorption=[];bins=defaultdict(list);verified_parts=0;verified_objects=0
    labels=['original','cache_initial']+[m['name'] for m in lock['models']]
    for split in ['development','audit','test']:
        folder=SOURCE/'feature_cache'/('test' if split=='test' else 'val');meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        gt=np.load(folder/'truth.npy',mmap_mode='r');first=np.load(folder/'first.npy',mmap_mode='r');legal=np.load(folder/'allowed.npy',mmap_mode='r')
        ids=np.array([i for i,e in enumerate(meta['objects']) if split=='test' or (e['partition'] in ['fit','tune'] if split=='development' else e['partition']=='audit')])
        for name in labels:
            path=ROOT/'predictions'/f'{split}_{name}.npz';assert path.stat().st_mtime>=(ROOT/'locked_models.json').stat().st_mtime
            with np.load(path) as a:
                assert np.array_equal(a['ids'],ids);pred=a['labels']
            assert pred.shape==(len(ids),2048)
            absorb=dict(split=split,name=name,small_gt_points=0,small_wrong_points=0,wrong_to_larger=0,wrong_to_largest=0,
                small_instances=0,small_no_correct_GT_point=0,small_no_predicted_label=0)
            for j,i in enumerate(ids):
                g=gt[i];f=first[i];z=pred[j];allowed=legal[i];allowed=allowed[allowed>=0];e=meta['objects'][i]
                assert np.isin(z,allowed).all()
                stats=check_object(g,f,z,allowed);counts=np.bincount(g,minlength=50);predcounts=np.bincount(z,minlength=50)
                absorb['small_gt_points']+=int(sum(counts[a] for a in allowed if 0<counts[a]<=102))
                row=objects[split,name,e['object_id']]
                for k in ['changed','wrong_to_right','right_to_wrong']:assert int(row[k])==stats[k]
                assert abs(float(row['instance_iou'])-stats['instance_iou'])<1e-12
                accumulated[split,name].append((e['category'],stats));verified_objects+=1
                for part in allowed:
                    n=int(counts[part]);tp=int(((g==part)&(z==part)).sum());fp=int(predcounts[part]-tp);union=n+fp;iou=tp/union if union else 1.
                    r=partrows[split,name,e['object_id'],int(part)]
                    assert int(r['gt'])==n and int(r['tp'])==tp and int(r['fp'])==fp and abs(float(r['iou'])-iou)<1e-12
                    verified_parts+=1
                    if n:
                        label='1-32' if n<=32 else '33-64' if n<=64 else '65-102' if n<=102 else '103-256' if n<=256 else '>256'
                        bins[split,name,label].append((n,tp,fp,iou,int(predcounts[part])))
                    if 0<n<=102:
                        wrong=(g==part)&(z!=part)
                        absorb['small_instances']+=1;absorb['small_wrong_points']+=int(wrong.sum())
                        absorb['wrong_to_larger']+=int((wrong&(counts[z]>n)).sum())
                        absorb['wrong_to_largest']+=int((wrong&(counts[z]==counts[allowed].max())).sum())
                        absorb['small_no_correct_GT_point']+=int(tp==0);absorb['small_no_predicted_label']+=int(predcounts[part]==0)
            absorb['fraction_wrong_to_larger']=absorb['wrong_to_larger']/absorb['small_wrong_points'] if absorb['small_wrong_points'] else 0.
            absorb['fraction_wrong_to_largest']=absorb['wrong_to_largest']/absorb['small_wrong_points'] if absorb['small_wrong_points'] else 0.
            absorption.append(absorb)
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
            else:assert row['small_precision']==''
        assert int(row['net_fixed'])==sums['wrong_to_right']-sums['right_to_wrong']
    for key,rows in accumulated.items():
        verify_summary(summary[key],rows)
        for cat in {c for c,r in rows}:verify_summary(category[*key,cat],[r for r in rows if r[0]==cat])
    for r in decision['development']:
        row=summary['development',r['name']]
        for k in ['small_mean_iou','instance_miou','class_miou','small_precision']:assert abs(float(row[k])-r[k])<1e-12
    old={(r['split'],r['policy']):r for r in read(SOURCE/'evaluation_summary.csv') if int(r['seed'])==-1}
    for split in ['development','audit','test']:
        for k in ['instance_miou','class_miou','small_mean_iou']:assert abs(float(summary[split,'original'][k])-float(old[split,'keep'][k]))<1e-12
    write_csv(ROOT/'small_part_absorption.csv',absorption)
    binrows=[]
    for (split,name,label),rs in bins.items():
        binrows.append(dict(split=split,name=name,point_bin=label,instances=len(rs),mean_iou=np.mean([r[3] for r in rs]),
            gt_points=sum(r[0] for r in rs),tp=sum(r[1] for r in rs),fp=sum(r[2] for r in rs),
            no_correct_GT_point=sum(r[1]==0 for r in rs),no_predicted_label=sum(r[4]==0 for r in rs)))
    write_csv(ROOT/'point_count_bins.csv',binrows)
    result=dict(all_passed=True,summary_rows=len(summary),category_rows=len(category),object_rows_checked=verified_objects,
        part_rows_checked=verified_parts,independent_confusion_matrix_metrics=True,source_backbone_unchanged=True,
        all_model_hashes_match=True,development_only_coefficient_selection=True,replication_rule_verified=True,
        split_ids_disjoint=True,all_predictions_legal=True,original_normal_baselines_reproduced=True,
        absorption_and_point_count_statistics_from_raw_labels=True)
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
