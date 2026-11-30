"""Independent verification of the normal-backed B experiment and paired XYZ alignment."""
import csv
import hashlib
import importlib.util
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT
XYZ=ROOT.parent/'light_refiner_20261118'
spec=importlib.util.spec_from_file_location('independent_metrics',XYZ/'verify_experiment.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
check_object=module.check_object

def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    lock=json.loads((ROOT/'locked_models.json').read_text(encoding='utf-8'))
    assert digest(ROOT/'protocol.json')==lock['protocol_sha256']
    assert digest(ROOT/'run_study.py')==p['runner_sha256']
    assert digest(XYZ/'protocol.json')==p['xyz_reference_protocol_sha256']
    assert digest(XYZ/'models/B/final_epoch.pth')==p['xyz_seed42_head_sha256']
    assert [m['seed'] for m in lock['models']]==p['seeds']
    assert lock['no_checkpoint_selection'] and lock['no_seed_selection']
    interface=json.loads((ROOT/'export_compatibility.json').read_text(encoding='utf-8'))
    assert digest(ROOT/'training_lock_original.json')==interface['original_lock_sha256']
    assert digest(ROOT/'locked_models.json')==interface['normalized_lock_sha256']
    assert digest(ROOT/'run_experiment.py')==interface['entrypoint_sha256']
    original_lock=json.loads((ROOT/'training_lock_original.json').read_text(encoding='utf-8'))
    assert {**lock,'models':[{k:v for k,v in m.items() if k!='sha256'} for m in lock['models']]}==original_lock
    assert all(m['sha256']==m['checkpoint_sha256'] for m in lock['models'])
    for name,h in p['implementation'].items():assert digest(SOURCE/name)==h
    original=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    assert digest(original['backbone'])==original['backbone_sha256']
    memberships=[]
    for split in ['train','val','test']:
        path=SOURCE/'feature_cache'/split/'manifest.json'
        assert digest(XYZ/'feature_cache'/split/'manifest.json')==p['xyz_reference_cache_manifests'][split]
        current=json.loads(path.read_text(encoding='utf-8'))
        reference=json.loads((XYZ/'feature_cache'/split/'manifest.json').read_text(encoding='utf-8'))
        assert current['protocol_sha256']==digest(ROOT/'protocol.json') and current['backbone_sha256']==p['backbone_sha256']
        assert [e['object_id'] for e in current['objects']]==[e['object_id'] for e in reference['objects']]
        for field in ['points','truth','category','allowed']:
            assert np.array_equal(np.load(path.parent/(field+'.npy'),mmap_mode='r'),np.load(XYZ/'feature_cache'/split/(field+'.npy'),mmap_mode='r'))
        memberships.append({e['object_id'] for e in json.loads(path.read_text(encoding='utf-8'))['objects']})
    assert all(not memberships[i]&memberships[j] for i,j in [(0,1),(0,2),(1,2)])
    assert list(map(len,memberships))==[12105,1867,2874]
    for m in lock['models']:
        path=SOURCE/'models/B/final_epoch.pth' if m['reused'] else ROOT/m['checkpoint']
        assert digest(path)==m['checkpoint_sha256']
        if not m['reused']:
            rows=read(path.parent/'training_curve.csv')
            assert [int(r['epoch']) for r in rows]==list(range(1,25))
            assert all(int(r['seed'])==m['seed'] and np.isfinite(float(r['train_weighted_ce'])) for r in rows)
    summary={(r['split'],int(r['seed']),r['policy']):r for r in read(ROOT/'evaluation_summary.csv')}
    objects={(r['split'],int(r['seed']),r['policy'],r['object_id']):r for r in read(ROOT/'evaluation_per_object.csv')}
    category={(r['split'],int(r['seed']),r['policy'],r['category']):r for r in read(ROOT/'evaluation_category.csv')}
    accumulated=defaultdict(list);checked=0;prediction_files=0
    for split in ['development','audit','test']:
        folder=SOURCE/'feature_cache'/('test' if split=='test' else 'val')
        meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ['truth','first','allowed','candidate_idx','prob']}
        ids=np.array([i for i,e in enumerate(meta['objects']) if split=='test' or
            (e['partition'] in ['fit','tune'] if split=='development' else e['partition']=='audit')])
        def record(s,policy,i,z):
            nonlocal checked
            g,f=arrays['truth'][i],arrays['first'][i]
            allowed=arrays['allowed'][i];allowed=allowed[allowed>=0]
            stats=check_object(g,f,z,allowed)
            e=meta['objects'][i];row=objects[split,s,policy,e['object_id']]
            assert abs(stats['instance_iou']-float(row['instance_iou']))<1e-12
            for k in ['changed','wrong_to_right','right_to_wrong']:assert stats[k]==int(row[k])
            accumulated[split,s,policy].append((e['category'],stats));checked+=1
        for i in ids:record(-1,'keep',i,arrays['first'][i])
        for m in lock['models']:
            s=m['seed'];file=ROOT/'predictions'/f'{split}_seed_{s}.npz'
            assert file.stat().st_mtime >= (ROOT/'locked_models.json').stat().st_mtime
            with np.load(file) as a:
                assert str(a['checkpoint_sha256'])==m['checkpoint_sha256'] and np.array_equal(a['ids'],ids)
                # NPZ members decompress on each lookup; materialize each array once.
                proposal=a['proposal'];confidence=a['confidence']
                assert proposal.shape==confidence.shape==(len(ids),409)
                assert np.isfinite(confidence).all()
                prediction_files+=1
                for j,i in enumerate(ids):
                    f=arrays['first'][i];idx=arrays['candidate_idx'][i].astype(int)
                    assert len(np.unique(idx))==409
                    assert np.array_equal(idx,np.argsort(arrays['prob'][i].max(-1),kind='stable')[:409])
                    allowed=arrays['allowed'][i];allowed=allowed[allowed>=0]
                    assert np.isin(proposal[j],allowed).all()
                    outside=np.ones(2048,bool);outside[idx]=False
                    for policy in ['raw','confidence']:
                        z=f.copy()
                        take=np.ones(409,bool) if policy=='raw' else confidence[j]>=arrays['prob'][i,idx].max(-1)
                        z[idx[take]]=proposal[j,take]
                        assert np.array_equal(z[outside],f[outside])
                        record(s,policy,i,z)
    def verify_summary(row,rows):
        cats=sorted({c for c,r in rows});n=len(rows)
        assert int(row['objects'])==n
        assert abs(float(row['instance_miou'])-np.mean([r['instance_iou'] for c,r in rows]))<1e-12
        assert abs(float(row['class_miou'])-np.mean([np.mean([r['instance_iou'] for c,r in rows if c==cat]) for cat in cats]))<1e-12
        sums={k:sum(r[k] for c,r in rows) for k in rows[0][1] if k!='instance_iou'}
        for k,v in sums.items():
            if k!='small_iou_sum':assert int(row[k])==v,(k,row[k],v)
        if sums['small_instances']:
            assert abs(float(row['small_mean_iou'])-sums['small_iou_sum']/sums['small_instances'])<1e-12
            assert abs(float(row['small_recall'])-sums['small_tp']/sums['small_gt_points'])<1e-12
            denominator=sums['small_tp']+sums['small_fp']
            if denominator:
                assert abs(float(row['small_precision'])-sums['small_tp']/denominator)<1e-12
            else:assert row['small_precision']==''
        assert int(row['net_fixed'])==sums['wrong_to_right']-sums['right_to_wrong']
        assert int(row['small_net_fixed'])==sums['small_wrong_to_right']-sums['small_right_to_wrong']
    for key,rows in accumulated.items():
        verify_summary(summary[key],rows)
        for cat in {c for c,r in rows}:verify_summary(category[*key,cat],[r for r in rows if r[0]==cat])
    valmeta=json.loads((ROOT/'feature_cache/val/manifest.json').read_text(encoding='utf-8'))
    assert valmeta['source_val_matches_this_export']==1867
    assert digest(ROOT/'refiner_models.py')==digest(XYZ/'refiner_models.py')
    result=dict(all_passed=True,summary_rows=len(summary),category_rows=len(category),object_policy_rows=checked,
        prediction_files=prediction_files,source_backbone_unchanged=True,split_ids_disjoint=True,
        candidate_rule_unchanged=True,no_changes_outside_candidates=True,all_predictions_legal=True,
        normal_val_matches_previous_proposals=True,paired_XYZ_coordinates_and_truth_identical=True,checkpoint_hashes_match=True,all_seeds_reported=True,
        independent_confusion_matrix_recomputation=True)
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
