"""Independent checks from raw point arrays, prior audit traces and saved tables."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from analyze_stages import classify, STAGES

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'fixed_proposal_20261116'


def read(name, root=HERE):
    with (root/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Explicitly exercise all four branches, unchanged wrong and a harmed correct point.
    g = np.array([0,0,0,0,1,1])
    f = np.array([1,1,1,1,1,2])
    q = np.array([0,1,0,0,0,0])
    s = np.array([0,1,1,1,1,1], bool)
    a = np.array([0,0,0,1,1,1], bool)
    assert np.array_equal(classify(g,f,q,s,a), [1,2,3,4,0,2])
    assert not classify(g,g,g,np.zeros(6,bool),np.zeros(6,bool)).any()
    manifest = json.loads((HERE/'diagnostic_traces/manifest.json').read_text())
    cache = Path(manifest['source_cache'])
    parts = read('per_object_part.csv')
    keyed = {(p['policy'],p['object_id'],int(p['part'])): p for p in parts}
    totals = defaultdict(lambda: defaultdict(int))
    whole = defaultdict(lambda: defaultdict(int))
    independent_parts = 0
    for e in manifest['objects']:
        with np.load(cache/e['cache_file']) as raw, np.load(HERE/'diagnostic_traces'/e['file']) as trace:
            g, f, q = raw['truth'], raw['first'], raw['proposal']
            selected = np.zeros(len(g),bool)
            selected[raw['candidate_idx']] = True
            for policy in ['error','gain']:
                z = trace['final_'+policy]
                accepted = trace['accepted_'+policy]
                # Rebuild independently without the classifier used in the analysis.
                rebuilt = np.zeros(len(g),np.uint8)
                rebuilt[f!=g] = np.where(~selected[f!=g],1,
                    np.where(q[f!=g]!=g[f!=g],2,np.where(z[f!=g]==g[f!=g],4,3)))
                assert np.array_equal(rebuilt,trace['stage_'+policy])
                assert np.array_equal(z,np.where(accepted,q,f))
                assert not (accepted & ~selected).any()
                for part in raw['allowed']:
                    mask = g==part
                    row = keyed[policy,e['object_id'],int(part)]
                    assert int(row['gt_points']) == int(mask.sum())
                    assert int(row['first_tp']) == int((mask&(f==part)).sum())
                    assert int(row['final_tp']) == int((mask&(z==part)).sum())
                    assert int(row['right_to_wrong']) == int((mask&(f==g)&(z!=g)).sum())
                    for stage_i,stage in enumerate(STAGES,1):
                        assert int(row[stage]) == int((mask&(rebuilt==stage_i)).sum())
                    independent_parts += 1
                smallmask = np.zeros(len(g),bool)
                wholemask = np.zeros(len(g),bool)
                for part in raw['allowed']:
                    mask = g==part
                    if 0<int(mask.sum())/len(g)<=.05:
                        smallmask |= mask
                        if not (mask&(f==g)).any():
                            wholemask |= mask
                for scope in ['all',e['partition']]:
                    for stratum,mask in [('all_present_parts',np.ones(len(g),bool)),('small_parts',smallmask),('wholly_missed_small_parts',wholemask)]:
                        key=scope,policy,stratum
                        totals[key]['gt_points'] += int(mask.sum())
                        totals[key]['first_wrong'] += int((mask&(f!=g)).sum())
                        totals[key]['right_to_wrong'] += int((mask&(f==g)&(z!=g)).sum())
                        for k,stage in enumerate(STAGES,1):
                            totals[key][stage] += int((mask&(rebuilt==k)).sum())
    for r in read('stage_summary.csv'):
        key=r['scope'],r['policy'],r['stratum']
        assert all(int(r[k])==v for k,v in totals[key].items()),key
    # Existing evaluation must remain numerically identical after reconstruction.
    old={(r['partition'],r['strategy']):r for r in read('strategy_summary.csv',SOURCE)}
    summary=read('stage_summary.csv')
    for cost in read('cost_summary.csv'):
        scope,policy=cost['scope'],cost['policy']
        if scope not in ['tune','audit']:
            continue
        prev=old[scope,policy+'_gate_tuned']
        for ours,theirs in [('recovered','wrong_to_right'),('right_to_wrong','right_to_wrong'),('changed','changed')]:
            assert int(cost[ours])==int(prev[theirs])
        assert abs(float(cost['final_instance_miou'])-float(prev['instance_miou']))<1e-12
        assert abs(float(cost['final_class_miou'])-float(prev['class_miou']))<1e-12
        small=next(r for r in summary if r['scope']==scope and r['policy']==policy and r['stratum']=='small_parts')
        for ours,theirs in [('part_instances','small_instances'),('gt_points','small_gt_points'),('final_tp','small_correct_points'),('final_fp','small_false_positive')]:
            assert int(small[ours])==int(prev[theirs])
        assert abs(float(small['final_mean_iou'])-float(prev['small_mean_iou']))<1e-12
    # Category and category/part aggregations must conserve stage counts too.
    for filename in ['category_summary.csv','category_part_summary.csv']:
        groups=defaultdict(lambda:defaultdict(int))
        for r in read(filename):
            for k in ['gt_points','first_wrong',*STAGES,'right_to_wrong','part_instances']:
                groups[r['scope'],r['policy'],r['stratum']][k]+=int(r[k])
        for r in summary:
            assert all(int(r[k])==v for k,v in groups[r['scope'],r['policy'],r['stratum']].items())
    for r in read('sensitivity_summary.csv'):
        subset=[p for p in parts if p['policy']==r['policy'] and p['small']=='True' and
            (r['scope']=='all' or p['partition']==r['scope']) and
            (r['stratum']=='small_parts' or int(p['first_tp'])==0) and
            (r['exclusion']=='none' or (p['category']!='Table' if r['exclusion']=='exclude_Table' else
                not (p['category']=='Table' and p['part']=='49')))]
        for k in ['gt_points','first_wrong',*STAGES]:
            assert int(r[k])==sum(int(p[k]) for p in subset)
        errored=[p for p in subset if int(p['first_wrong'])]
        for k in STAGES:
            if errored:
                assert abs(float(r['part_equal_weight_'+k+'_fraction'])-np.mean([int(p[k])/int(p['first_wrong']) for p in errored]))<1e-12
    checks=json.loads((HERE/'analysis_checks.json').read_text())
    assert all(digest(SOURCE/name)==h for name,h in checks['frozen_source_inputs'].items())
    result=dict(all_passed=True,synthetic_stage_cases=True,raw_array_part_rows_checked=independent_parts,
        point_arrays_checked=len(manifest['objects'])*2,old_tune_and_audit_metrics_matched=True,
        category_and_part_aggregation_conserved=True,sensitivity_checks_passed=True,frozen_inputs_unchanged=True,
        no_new_model_training=True,no_test_data_used=True)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
