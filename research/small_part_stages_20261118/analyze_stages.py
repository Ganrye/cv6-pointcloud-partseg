"""Post-hoc failure-stage diagnosis. Frozen predictions, gates and thresholds only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'fixed_proposal_20261116'
STAGES = ['not_selected', 'proposal_wrong', 'correct_proposal_rejected', 'recovered']
POLICIES = ['error', 'gain']


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Empty table: {path}')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ratio(a, b):
    return a / b if b else None


def classify(g, f, q, selected, accepted):
    """Every initial error belongs to exactly one stage; initial correct = 0."""
    wrong = f != g
    code = np.zeros(len(g), dtype=np.uint8)
    code[wrong & ~selected] = 1
    code[wrong & selected & (q != g)] = 2
    code[wrong & selected & (q == g) & ~accepted] = 3
    code[wrong & selected & (q == g) & accepted] = 4
    assert np.array_equal(code > 0, wrong)
    return code


def aggregate(rows):
    count_keys = ['gt_points', 'first_wrong', *STAGES, 'proposal_unchanged_wrong',
                  'proposal_changed_still_wrong', 'outside_correct_full_proposal',
                  'full_proposal_correct_on_initial_wrong', 'first_tp', 'final_tp',
                  'first_predicted', 'final_predicted', 'first_fp', 'final_fp',
                  'right_to_wrong', 'added_fp', 'removed_fp', 'added_fp_from_largest',
                  'harmful_fp_from_largest', 'harmful_proposal_gt_points']
    r = dict(objects=len({p['object_id'] for p in rows}), part_instances=len(rows))
    r.update({k: sum(p[k] for p in rows) for k in count_keys})
    r['first_mean_iou'] = float(np.mean([p['first_iou'] for p in rows])) if rows else None
    r['final_mean_iou'] = float(np.mean([p['final_iou'] for p in rows])) if rows else None
    for k in STAGES:
        r[k + '_fraction_of_initial_errors'] = ratio(r[k], r['first_wrong'])
    r['candidate_error_coverage'] = ratio(r['first_wrong'] - r['not_selected'], r['first_wrong'])
    r['correct_proposal_available_fraction'] = ratio(r['correct_proposal_rejected'] + r['recovered'], r['first_wrong'])
    r['full_proposal_correct_fraction'] = ratio(r['full_proposal_correct_on_initial_wrong'], r['first_wrong'])
    r['first_micro_recall'] = ratio(r['first_tp'], r['gt_points'])
    r['final_micro_recall'] = ratio(r['final_tp'], r['gt_points'])
    r['first_micro_precision'] = ratio(r['first_tp'], r['first_predicted'])
    r['final_micro_precision'] = ratio(r['final_tp'], r['final_predicted'])
    r['net_correct_points'] = r['recovered'] - r['right_to_wrong']
    wholly = [p for p in rows if p['gt_points'] > 0 and p['first_tp'] == 0]
    r['initial_wholly_missed_instances'] = len(wholly)
    r['initial_no_predicted_label_instances'] = sum(p['first_predicted'] == 0 for p in wholly)
    r['wholly_missed_any_candidate'] = sum(p['selected_gt'] > 0 for p in wholly)
    r['wholly_missed_any_correct_proposal'] = sum(p['correct_proposal_rejected'] + p['recovered'] > 0 for p in wholly)
    r['wholly_missed_any_recovered'] = sum(p['final_tp'] > 0 for p in wholly)
    r['wholly_missed_recovered_half'] = sum(p['final_tp'] * 2 >= p['gt_points'] for p in wholly)
    r['final_wholly_missed_instances'] = sum(p['gt_points'] > 0 and p['final_tp'] == 0 for p in rows)
    r['newly_wholly_lost_instances'] = sum(p['first_tp'] > 0 and p['final_tp'] == 0 for p in rows)
    assert r['first_wrong'] == sum(r[k] for k in STAGES)
    assert r['final_tp'] == r['first_tp'] + r['recovered'] - r['right_to_wrong']
    assert r['final_fp'] == r['first_fp'] + r['added_fp'] - r['removed_fp']
    return r


def matches(p, stratum):
    return p['gt_points'] > 0 and (stratum == 'all_present_parts' or
        (p['small'] and (stratum == 'small_parts' or p['first_tp'] == 0)))


def main():
    cache = SOURCE / 'cache'
    meta = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    choices = json.loads((SOURCE / 'chosen_thresholds.json').read_text(encoding='utf-8'))
    with np.load(SOURCE / 'fitted_gates.npz') as a:
        gates = {k: a[k] for k in a.files}
    assert len(meta['objects']) == 1867
    audit_traces = {}
    for policy in POLICIES:
        root = SOURCE / 'audit_traces' / policy
        audit_traces[policy] = {e['object_id']: root / e['file'] for e in json.loads((root / 'manifest.json').read_text())['objects']}
    trace_root = HERE / 'diagnostic_traces'
    (trace_root / 'objects').mkdir(parents=True, exist_ok=True)
    part_rows, obj_rows, entries, input_hashes = [], [], [], []
    audit_equal = 0
    for i, entry in enumerate(meta['objects']):
        path = cache / entry['file']
        input_hashes.append(dict(file=entry['file'], sha256=sha(path)))
        with np.load(path, allow_pickle=False) as a:
            d = {k: a[k] for k in a.files}
        g, f, q, idx = d['truth'], d['first'], d['proposal'], d['candidate_idx'].astype(int)
        n = len(g)
        assert n == 2048 and len(idx) == 409 and len(np.unique(idx)) == 409
        assert all(np.isin(x, d['allowed']).all() for x in [g, f, q])
        selected = np.zeros(n, bool)
        selected[idx] = True
        eligible_local = f[idx] != q[idx]
        elig = idx[eligible_local]
        x = d['features'][eligible_local].astype(np.float64)
        probs = expit(((x - gates['mean']) / gates['scale']) @ gates['weight'] + gates['bias'])
        counts = {int(p): int((g == p).sum()) for p in d['allowed']}
        small_parts = [p for p, count in counts.items() if 0 < count / n <= .05]
        small_gt = np.isin(g, small_parts)
        largest_parts = [p for p, count in counts.items() if count == max(counts.values())]
        largest_gt = np.isin(g, largest_parts)
        saved = dict(selected=selected)
        for policy, j in [('error', 0), ('gain', 2)]:
            threshold = choices[policy]['threshold']
            accepted = np.zeros(n, bool)
            accepted[elig] = probs[:, j] - probs[:, j + 1] > threshold
            z = np.where(accepted, q, f)
            code = classify(g, f, q, selected, accepted)
            changed = z != f
            harm = (f == g) & (z != g)
            fixed = (f != g) & (z == g)
            assert np.array_equal(code == 4, fixed)
            assert not (accepted & ~selected).any()
            saved.update({f'final_{policy}': z, f'accepted_{policy}': accepted, f'stage_{policy}': code})
            if entry['partition'] == 'audit':
                with np.load(audit_traces[policy][entry['object_id']]) as a:
                    for key, value in [('truth', g), ('first', f), ('selected', selected), ('accepted', accepted), ('final', z)]:
                        assert np.array_equal(a[key], value), (entry['object_id'], policy, key)
                audit_equal += 1
            prs = []
            for part in d['allowed'].astype(int):
                gt = g == part
                fp0 = (f == part) & ~gt
                fp1 = (z == part) & ~gt
                tp0 = int((gt & (f == part)).sum())
                tp1 = int((gt & (z == part)).sum())
                pred0, pred1 = int((f == part).sum()), int((z == part).sum())
                u0, u1 = counts[part] + pred0 - tp0, counts[part] + pred1 - tp1
                row = dict(policy=policy, partition=entry['partition'], object_id=entry['object_id'],
                    category=entry['category'], part=int(part), gt_points=counts[part],
                    gt_fraction=counts[part]/n, small=bool(part in small_parts),
                    first_wrong=int((gt & (f != g)).sum()),
                    **{name: int((gt & (code == k)).sum()) for k, name in enumerate(STAGES, 1)},
                    selected_gt=int((gt & selected).sum()),
                    proposal_unchanged_wrong=int((gt & (code == 2) & (q == f)).sum()),
                    proposal_changed_still_wrong=int((gt & (code == 2) & (q != f)).sum()),
                    outside_correct_full_proposal=int((gt & (f != g) & ~selected & (q == g)).sum()),
                    full_proposal_correct_on_initial_wrong=int((gt & (f != g) & (q == g)).sum()),
                    harmful_proposal_gt_points=int((gt & (f == g) & selected & (q != g)).sum()),
                    right_to_wrong=int((gt & harm).sum()), first_tp=tp0, final_tp=tp1,
                    first_predicted=pred0, final_predicted=pred1, first_fp=int(fp0.sum()), final_fp=int(fp1.sum()),
                    added_fp=int((fp1 & changed).sum()), removed_fp=int((fp0 & changed).sum()),
                    added_fp_from_largest=int((fp1 & changed & largest_gt).sum()),
                    harmful_fp_from_largest=int((fp1 & harm & largest_gt).sum()),
                    first_iou=tp0/u0 if u0 else 1., final_iou=tp1/u1 if u1 else 1.,
                    newly_activated_absent=bool(counts[part] == 0 and pred0 == 0 and pred1 > 0),
                    cleared_absent_false_label=bool(counts[part] == 0 and pred0 > 0 and pred1 == 0))
                assert row['first_wrong'] == sum(row[k] for k in STAGES)
                assert tp1 == tp0 + row['recovered'] - row['right_to_wrong']
                assert row['final_fp'] == row['first_fp'] + row['added_fp'] - row['removed_fp']
                prs.append(row)
            small = [p for p in prs if p['small']]
            obj = dict(policy=policy, partition=entry['partition'], object_id=entry['object_id'], category=entry['category'],
                points=n, candidate_points=int(selected.sum()), eligible_points=len(elig), first_wrong=int((f != g).sum()),
                **{name: int((code == k).sum()) for k, name in enumerate(STAGES, 1)},
                right_to_wrong=int(harm.sum()), changed=int(changed.sum()),
                wrong_to_other_wrong=int((changed & (f != g) & (z != g)).sum()),
                small_instances=len(small), small_gt_points=int(small_gt.sum()),
                small_first_wrong=int(((f != g) & small_gt).sum()), small_recovered=int((fixed & small_gt).sum()),
                small_right_to_wrong=int((harm & small_gt).sum()),
                added_fp_to_small=sum(p['added_fp'] for p in small),
                removed_fp_from_small=sum(p['removed_fp'] for p in small),
                added_fp_from_largest_to_small=sum(p['added_fp_from_largest'] for p in small),
                harmful_fp_from_largest_to_small=sum(p['harmful_fp_from_largest'] for p in small),
                absent_part_opportunities=sum(p['gt_points'] == 0 and p['first_predicted'] == 0 for p in prs),
                newly_activated_absent_parts=sum(p['newly_activated_absent'] for p in prs),
                new_absent_fp_points=sum(p['final_predicted'] for p in prs if p['newly_activated_absent']),
                cleared_absent_false_labels=sum(p['cleared_absent_false_label'] for p in prs),
                first_instance_iou=float(np.mean([p['first_iou'] for p in prs])),
                final_instance_iou=float(np.mean([p['final_iou'] for p in prs])))
            assert obj['changed'] == obj['recovered'] + obj['right_to_wrong'] + obj['wrong_to_other_wrong']
            part_rows.extend(prs)
            obj_rows.append(obj)
        file = f'objects/{i:04d}.npz'
        np.savez_compressed(trace_root / file, **saved)
        entries.append({**entry, 'cache_file': entry['file'], 'file': file})
        if (i+1) % 400 == 0:
            print(f'Processed {i+1}/1867 objects; gate/trace matches={audit_equal}', flush=True)
    write_csv(HERE / 'per_object_part.csv', part_rows)
    write_csv(HERE / 'per_object.csv', obj_rows)
    write_csv(HERE / 'source_cache_hashes.csv', input_hashes)
    write_csv(HERE / 'wholly_missed_small_parts.csv', [p for p in part_rows if p['small'] and p['first_tp'] == 0])
    write_csv(HERE / 'absent_label_changes.csv', [p for p in part_rows if p['newly_activated_absent'] or p['cleared_absent_false_label']])
    strata = ['all_present_parts', 'small_parts', 'wholly_missed_small_parts']
    totals, categories, category_parts, costs, sensitivity = [], [], [], [], []
    for scope in ['all', 'fit', 'tune', 'audit']:
        for policy in POLICIES:
            ps = [p for p in part_rows if p['policy'] == policy and (scope == 'all' or p['partition'] == scope)]
            objs = [o for o in obj_rows if o['policy'] == policy and (scope == 'all' or o['partition'] == scope)]
            for stratum in strata:
                selected = [p for p in ps if matches(p, stratum)]
                totals.append(dict(scope=scope, policy=policy, stratum=stratum, **aggregate(selected)))
                groups = defaultdict(list)
                cp = defaultdict(list)
                for p in selected:
                    groups[p['category']].append(p)
                    cp[p['category'], p['part']].append(p)
                for cat, rows in sorted(groups.items()):
                    categories.append(dict(scope=scope, policy=policy, stratum=stratum, category=cat, **aggregate(rows)))
                for (cat, part), rows in sorted(cp.items()):
                    category_parts.append(dict(scope=scope, policy=policy, stratum=stratum, category=cat, part=part, **aggregate(rows)))
                if stratum != 'all_present_parts':
                    for exclusion in ['none', 'exclude_Table49', 'exclude_Table']:
                        subset = [p for p in selected if exclusion == 'none' or
                            (p['category'] != 'Table' if exclusion == 'exclude_Table' else
                             not (p['category'] == 'Table' and p['part'] == 49))]
                        stats = aggregate(subset)
                        errored = [p for p in subset if p['first_wrong']]
                        stats['initially_errored_part_instances'] = len(errored)
                        for name in STAGES:
                            stats['part_equal_weight_' + name + '_fraction'] = float(np.mean([p[name]/p['first_wrong'] for p in errored])) if errored else None
                        sensitivity.append(dict(scope=scope, policy=policy, stratum=stratum, exclusion=exclusion, **stats))
            keys = ['points', 'candidate_points', 'eligible_points', 'first_wrong', *STAGES, 'right_to_wrong', 'changed',
                'wrong_to_other_wrong', 'small_instances', 'small_gt_points', 'small_first_wrong', 'small_recovered',
                'small_right_to_wrong', 'added_fp_to_small', 'removed_fp_from_small', 'added_fp_from_largest_to_small',
                'harmful_fp_from_largest_to_small', 'absent_part_opportunities', 'newly_activated_absent_parts',
                'new_absent_fp_points', 'cleared_absent_false_labels']
            cost = dict(scope=scope, policy=policy, objects=len(objs), **{k: sum(o[k] for o in objs) for k in keys})
            cost['new_absent_activation_rate'] = ratio(cost['newly_activated_absent_parts'], cost['absent_part_opportunities'])
            cost['small_net_correct_points'] = cost['small_recovered'] - cost['small_right_to_wrong']
            cost['small_net_added_fp'] = cost['added_fp_to_small'] - cost['removed_fp_from_small']
            cost['all_net_correct_points'] = cost['recovered'] - cost['right_to_wrong']
            cost['first_instance_miou'] = float(np.mean([o['first_instance_iou'] for o in objs]))
            cost['final_instance_miou'] = float(np.mean([o['final_instance_iou'] for o in objs]))
            cats = {o['category'] for o in objs}
            cost['first_class_miou'] = float(np.mean([np.mean([o['first_instance_iou'] for o in objs if o['category'] == c]) for c in cats]))
            cost['final_class_miou'] = float(np.mean([np.mean([o['final_instance_iou'] for o in objs if o['category'] == c]) for c in cats]))
            costs.append(cost)
    write_csv(HERE / 'stage_summary.csv', totals)
    write_csv(HERE / 'category_summary.csv', categories)
    write_csv(HERE / 'category_part_summary.csv', category_parts)
    write_csv(HERE / 'cost_summary.csv', costs)
    write_csv(HERE / 'sensitivity_summary.csv', sensitivity)
    inputs = {str(path.relative_to(SOURCE)): sha(path) for path in [cache/'manifest.json', SOURCE/'fitted_gates.npz', SOURCE/'chosen_thresholds.json', SOURCE/'protocol.json']}
    protocol = dict(date='2026-11-18', kind='post-hoc descriptive failure-stage audit', source=str(SOURCE),
        objects=len(meta['objects']), scopes=['all', 'fit', 'tune', 'audit'], small_definition='0 < GT sampled points / 2048 <= 0.05',
        wholly_missed_definition='GT present and zero correctly predicted GT points initially; false positives elsewhere do not count as recognition',
        stage_codes={'0':'initially correct', **{str(i): k for i,k in enumerate(STAGES,1)}},
        thresholds={k: choices[k]['threshold'] for k in POLICIES}, no_training=True, no_threshold_tuning=True,
        interpretation='all = descriptive only, fit/tune/audit reported separately; audit already inspected in previous study; no new independent test',
        replacement_sampling=meta['sampling'], source_input_hashes=inputs)
    (HERE/'diagnosis_protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    (trace_root/'manifest.json').write_text(json.dumps(dict(schema='failure-stages-v1', objects=entries, source_cache=str(cache),
        source_checkpoint_sha256={s['name']: s['sha256'] for s in meta['sources']}, stage_codes=protocol['stage_codes']), ensure_ascii=False, indent=2), encoding='utf-8')
    assert audit_equal == 736
    (HERE/'analysis_checks.json').write_text(json.dumps(dict(all_passed=True, source_objects=len(meta['objects']),
        audit_policy_traces_exactly_matched=audit_equal, part_rows=len(part_rows), object_rows=len(obj_rows),
        point_stage_conservation=True, correction_harm_conservation=True, false_positive_conservation=True,
        frozen_source_inputs=inputs), indent=2), encoding='utf-8')
    print(json.dumps({'done': True, 'part_rows':len(part_rows), 'audit_matches':audit_equal}), flush=True)


if __name__ == '__main__':
    main()
