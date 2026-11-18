"""Correct new answers on points where BOTH existing models failed."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'fixed_proposal_20261116'/'cache'


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    oldmeta=json.loads((OLD/'manifest.json').read_text())
    old={e['object_id']:e for e in oldmeta['objects'] if e['partition']=='audit'}
    lock=json.loads((HERE/'locked_models.json').read_text())
    rows=[];totals=defaultdict(lambda:defaultdict(int))
    for info in lock['models']+lock['diagnostic_models']:
        variant=info['variant'];root=HERE/'traces/audit'/variant
        manifest=json.loads((root/'manifest.json').read_text())
        for e in manifest['objects']:
            with np.load(OLD/old[e['object_id']]['file']) as original,np.load(root/e['file']) as tr:
                g=original['truth'];f=original['first'];normal=original['proposal'];q=tr['proposal'];selected=np.zeros(2048,bool);selected[original['candidate_idx']]=True
                assert np.array_equal(tr['first'],f) and np.array_equal(tr['truth'],g)
                for part in original['allowed']:
                    gt=g==part;n=int(gt.sum())
                    if n==0:continue
                    small=n<=102;wrong=gt&(f!=g)&selected
                    both_wrong=wrong&(normal!=g);same_wrong=both_wrong&(normal==f)
                    normal_correct=wrong&(normal==g);new_correct=q==g
                    row=dict(variant=variant,object_id=e['object_id'],category=e['category'],part=int(part),small=small,gt=n,
                        initial_wrong_points=int((gt&(f!=g)).sum()),selected_initial_wrong=int(wrong.sum()),
                        both_old_models_wrong_selected=int(both_wrong.sum()),both_old_same_wrong_label=int(same_wrong.sum()),
                        new_correct_on_both_old_wrong=int((both_wrong&new_correct).sum()),
                        new_correct_on_same_old_wrong=int((same_wrong&new_correct).sum()),
                        old_normal_correct_selected=int(normal_correct.sum()),new_keeps_old_normal_correct=int((normal_correct&new_correct).sum()),
                        new_loses_old_normal_correct=int((normal_correct&~new_correct).sum()),new_total_beneficial_proposals=int((wrong&new_correct).sum()),
                        old_normal_harmful_small_true_points=int((gt&(f==g)&selected&(normal!=g)).sum()),
                        new_harmful_small_true_points=int((gt&(f==g)&(q!=g)).sum()),
                        first_tp=int((gt&(f==g)).sum()),new_tp=int((gt&new_correct).sum()))
                    assert row['new_total_beneficial_proposals']==row['new_correct_on_both_old_wrong']+row['new_keeps_old_normal_correct']
                    rows.append(row)
                    for stratum in ['all_present_parts']+(['small_parts'] if small else []):
                        for exclusion in ['none','exclude_Table49','exclude_Table']:
                            if exclusion=='exclude_Table49' and e['category']=='Table' and part==49:continue
                            if exclusion=='exclude_Table' and e['category']=='Table':continue
                            a=totals[variant,stratum,exclusion]
                            for k,v in row.items():
                                if isinstance(v,int) and not isinstance(v,bool) and k!='part':a[k]+=v
                            a['part_instances']+=1
                            if small and row['first_tp']==0:
                                a['initial_wholly_missed_small']+=1
                                if row['old_normal_correct_selected']==0:
                                    a['wholly_missed_with_no_old_correct_proposal']+=1
                                    a['those_with_any_new_correct']+=row['new_tp']>0
                                    a['those_with_half_new_correct']+=row['new_tp']*2>=n
    summary=[];keys=sorted({k for a in totals.values() for k in a})
    for (variant,stratum,exclusion),a in sorted(totals.items()):
        r=dict(variant=variant,stratum=stratum,exclusion=exclusion,**{k:a[k] for k in keys})
        n=r['both_old_models_wrong_selected'];r['fraction_of_both_old_wrong_newly_correct']=r['new_correct_on_both_old_wrong']/n if n else None
        r['net_beneficial_proposals_vs_normal']=r['new_total_beneficial_proposals']-r['old_normal_correct_selected']
        summary.append(r)
    write_csv(HERE/'proposal_complementarity_per_part.csv',rows)
    write_csv(HERE/'proposal_complementarity_summary.csv',summary)
    print(json.dumps([r for r in summary if r['stratum']=='small_parts' and r['exclusion']=='none']),flush=True)


if __name__=='__main__':main()
