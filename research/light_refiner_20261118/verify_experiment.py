"""Recompute final metrics from saved point labels using independent confusion matrices."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def confusion(g,z):
    return np.bincount(g.astype(int)*50+z.astype(int),minlength=2500).reshape(50,50)


def check_object(g,f,z,allowed):
    initial=confusion(g,f);final=confusion(g,z)
    counts=initial.sum(1);p0=initial.sum(0);p1=final.sum(0);t0=initial.diagonal();t1=final.diagonal()
    small=allowed[(counts[allowed]>0)&(counts[allowed]<=102)]
    whole=small[t0[small]==0]
    result=dict(wrong_to_right=int(((f!=g)&(z==g)).sum()),right_to_wrong=int(((f==g)&(z!=g)).sum()),changed=int((f!=z).sum()),
        small_instances=len(small),small_gt_points=int(counts[small].sum()),small_tp=int(t1[small].sum()),small_fp=int((p1[small]-t1[small]).sum()),
        small_wrong_to_right=sum(int(((g==part)&(f!=g)&(z==g)).sum()) for part in small),
        small_right_to_wrong=sum(int(((g==part)&(f==g)&(z!=g)).sum()) for part in small),
        small_added_fp=sum(int(((g!=part)&(z==part)&(f!=part)).sum()) for part in small),
        small_removed_fp=sum(int(((g!=part)&(f==part)&(z!=part)).sum()) for part in small),
        initial_wholly_missed_small=len(whole),wholly_missed_small_any_recovered=int((t1[whole]>0).sum()),
        wholly_missed_small_half_recovered=int((2*t1[whole]>=counts[whole]).sum()),final_wholly_missed_small=int((t1[small]==0).sum()),
        newly_wholly_lost_small=int(((t0[small]>0)&(t1[small]==0)).sum()),
        new_absent_part_activations=int(((counts[allowed]==0)&(p0[allowed]==0)&(p1[allowed]>0)).sum()))
    union=counts+p1-t1;iou=np.divide(t1,union,out=np.ones(50,float),where=union>0)
    result['instance_iou']=float(iou[allowed].mean())
    result['small_iou_sum']=float(iou[small].sum())
    return result


def main():
    protocol=json.loads((HERE/'protocol.json').read_text())
    lock=json.loads((HERE/'locked_models.json').read_text())
    assert lock['protocol_sha256']==digest(HERE/'protocol.json')
    locked=lock['models']+lock.get('diagnostic_models',[])
    assert all(digest(HERE/e['checkpoint'])==e['sha256'] for e in locked)
    assert digest(protocol['backbone'])==protocol['backbone_sha256']
    summary={(r['split'],r['variant'],r['policy']):r for r in read(HERE/'evaluation_summary.csv')}
    object_rows={(r['split'],r['variant'],r['policy'],r['object_id']):r for r in read(HERE/'evaluation_per_object.csv')}
    checked=0;all_results=defaultdict(list)
    for split,cache_name in [('audit','val'),('test','test')]:
        folder=HERE/'feature_cache'/cache_name
        meta=json.loads((folder/'manifest.json').read_text())
        gt=np.load(folder/'truth.npy',mmap_mode='r');first=np.load(folder/'first.npy',mmap_mode='r')
        legal=np.load(folder/'allowed.npy',mmap_mode='r');candidate=np.load(folder/'candidate_idx.npy',mmap_mode='r');prob=np.load(folder/'prob.npy',mmap_mode='r')
        ids=[i for i,e in enumerate(meta['objects']) if split=='test' or e['partition']=='audit']
        for i in ids:
            e=meta['objects'][i];allowed=np.array(legal[i]);allowed=allowed[allowed>=0]
            stats=check_object(gt[i],first[i],first[i],allowed)
            all_results[split,'XYZ','keep'].append((e['category'],stats))
        for info in locked:
            variant=info['variant']
            root=HERE/'traces'/split/variant
            manifest=json.loads((root/'manifest.json').read_text())
            assert len(manifest['objects'])==len(ids)
            for e in manifest['objects']:
                i=e['cache_index'];allowed=np.array(legal[i]);allowed=allowed[allowed>=0]
                with np.load(root/e['file']) as a:
                    g=a['truth'];f=a['first'];q=a['proposal'];idx=a['candidate_idx'].astype(int)
                    assert np.array_equal(g,gt[i]) and np.array_equal(f,first[i]) and np.array_equal(idx,candidate[i])
                    outside=np.ones(2048,bool);outside[idx]=False
                    assert np.array_equal(q[outside],f[outside]) and np.isin(q,allowed).all()
                    for policy in ['raw','confidence','oracle']:
                        z=f.copy()
                        if policy=='raw':z=q.copy()
                        if policy=='confidence':
                            apply=a['proposal_confidence']>=np.asarray(prob[i,idx]).max(-1);z[idx[apply]]=q[idx[apply]]
                        if policy=='oracle':
                            apply=(f!=g)&(q==g);z[apply]=q[apply]
                        stats=check_object(g,f,z,allowed)
                        row=object_rows[split,variant,policy,e['object_id']]
                        for k in ['wrong_to_right','right_to_wrong','changed']:assert stats[k]==int(row[k])
                        assert abs(stats['instance_iou']-float(row['instance_iou']))<1e-12
                        all_results[split,variant,policy].append((e['category'],stats));checked+=1
    for key,rows in all_results.items():
        previous=summary[key]
        assert int(previous['objects'])==len(rows)
        cats={c for c,r in rows}
        instance=np.mean([r['instance_iou'] for c,r in rows])
        cls=np.mean([np.mean([r['instance_iou'] for c,r in rows if c==cat]) for cat in cats])
        assert abs(float(previous['instance_miou'])-instance)<1e-12
        assert abs(float(previous['class_miou'])-cls)<1e-12
        sums={k:sum(r[k] for c,r in rows) for k in rows[0][1] if k!='instance_iou'}
        for k,v in sums.items():
            if k!='small_iou_sum':assert int(previous[k])==v,(key,k)
        assert abs(float(previous['small_mean_iou'])-sums['small_iou_sum']/sums['small_instances'])<1e-12
        assert abs(float(previous['small_recall'])-sums['small_tp']/sums['small_gt_points'])<1e-12
        assert abs(float(previous['small_precision'])-sums['small_tp']/(sums['small_tp']+sums['small_fp']))<1e-12
    # Confirm that chosen epochs really maximize the predeclared development criterion.
    baseline=json.loads((HERE/'development_baseline.json').read_text())
    infos=[]
    for variant in ['A','B','C']:
        info=json.loads((HERE/'models'/variant/'complete.json').read_text());infos.append(info)
        candidates=[(baseline['small_mean_iou'],baseline['instance_miou'],0,0)]
        for r in read(HERE/'models'/variant/'training_curve.csv'):
            if float(r['dev_instance_miou'])>=baseline['instance_miou']-.002 and float(r['dev_class_miou'])>=baseline['class_miou']-.005:
                candidates.append((float(r['dev_small_mean_iou']),float(r['dev_instance_miou']),-int(r['dev_right_to_wrong']),int(r['epoch'])))
        best=max(candidates,key=lambda x:x[:3])
        assert best[3]==info['selected_epoch'],variant
    chosen=max(infos,key=lambda i:(i['development']['small_mean_iou'],i['development']['instance_miou'],-i['development']['right_to_wrong'],-ord(i['variant'])))
    assert chosen['variant']==lock['selected_variant']
    # The old initial XYZ audit is unchanged.
    baseline_audit=summary['audit','XYZ','keep']
    assert abs(float(baseline_audit['instance_miou'])-.8558270163178775)<1e-12
    complementary=read(HERE/'proposal_complementarity_per_part.csv')
    for r in read(HERE/'proposal_complementarity_summary.csv'):
        subset=[p for p in complementary if p['variant']==r['variant'] and
            (r['stratum']=='all_present_parts' or p['small']=='True') and
            (r['exclusion']=='none' or (p['category']!='Table' if r['exclusion']=='exclude_Table' else
                not (p['category']=='Table' and p['part']=='49')))]
        for k in ['both_old_models_wrong_selected','new_correct_on_both_old_wrong','new_loses_old_normal_correct','new_total_beneficial_proposals']:
            assert int(r[k])==sum(int(p[k]) for p in subset)
        assert int(r['net_beneficial_proposals_vs_normal'])==int(r['new_correct_on_both_old_wrong'])-int(r['new_loses_old_normal_correct'])
    result=dict(all_passed=True,independent_confusion_matrix_summary_rows=len(all_results),
        independent_object_policy_rows_checked=checked,development_checkpoint_selection_verified=True,
        source_backbone_unchanged=True,head_checkpoints_match_pretest_lock=True,
        old_and_new_proposal_complementarity_conserved=True,
        candidate_masks_unchanged=True,no_changes_outside_candidates=True,all_predictions_legal=True,
        known_XYZ_audit_reproduced=True)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
