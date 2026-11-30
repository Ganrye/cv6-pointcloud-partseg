"""Census XYZ errors from small GT parts to larger parts within each object."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def aggregate(rows):
    gt=sum(r['gt_points'] for r in rows);wrong=sum(r['wrong_points'] for r in rows)
    biggest=sum(r['to_largest_points'] for r in rows);larger=sum(r['to_any_larger_points'] for r in rows)
    return {'part_instances':len(rows),'gt_points':gt,'wrong_points':wrong,
        'to_largest_points':biggest,'to_any_larger_points':larger,
        'error_rate':wrong/gt if gt else None,
        'fraction_errors_to_largest':biggest/wrong if wrong else None,
        'fraction_errors_to_any_larger':larger/wrong if wrong else None,
        'fraction_gt_to_largest':biggest/gt if gt else None,
        'median_gt_points':float(np.median([r['gt_points'] for r in rows])) if rows else None,
        'mean_part_iou':float(np.mean([r['iou'] for r in rows])) if rows else None,
        'completely_unpredicted':sum(r['pred_points']==0 for r in rows),
        'at_least_half_gt_to_largest':sum(r['to_largest_points']/r['gt_points']>=.5 for r in rows),
        'all_gt_to_largest':sum(r['to_largest_points']==r['gt_points'] for r in rows),
        'small_iou_below20_largest_iou_atleast80':sum(r['iou']<.2 and r['largest_mean_iou']>=.8 for r in rows),
        'reverse_largest_to_small_points':sum(r['reverse_largest_to_small_points'] for r in rows)}


def main():
    out=RESULTS/'small_part_absorption';out.mkdir(exist_ok=True)
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    expected={(r['object_id'],int(r['part'])):r for r in read(RESULTS/'XYZ/analysis/per_shape_parts.csv')}
    records=[];transition_rows=[];pooled=np.zeros((50,50),dtype=np.int64)
    for item in read(evaluation/'all_predictions/manifest.csv'):
        with np.load(evaluation/'all_predictions'/item['file']) as d:
            gt,pred=d['truth'],d['prediction']
            m=np.bincount(gt.astype(int)*50+pred.astype(int),minlength=2500).reshape(50,50)
        pooled+=m;counts=m.sum(axis=1);predcounts=m.sum(axis=0)
        largest=np.flatnonzero(counts==counts.max())
        for part in np.flatnonzero(counts):
            total=int(counts[part]);correct=int(m[part,part]);predicted=int(predcounts[part])
            iou=correct/(total+predicted-correct)
            assert total==int(expected[(item['object_id'],int(part))]['gt_points'])
            assert abs(iou-float(expected[(item['object_id'],int(part))]['iou']))<1e-10
            larger=np.flatnonzero(counts>total)
            targets=largest[largest!=part]
            row={'object_id':item['object_id'],'category':item['category'],'part':int(part),'gt_points':total,
                'gt_fraction':total/len(gt),'pred_points':predicted,'correct_points':correct,
                'wrong_points':total-correct,'iou':iou,'largest_gt_parts':'/'.join(map(str,largest)),
                'largest_part_gt_points':int(counts.max()),'largest_size_ratio':float(counts.max()/total),
                'largest_mean_iou':float(np.mean([m[j,j]/(counts[j]+predcounts[j]-m[j,j]) for j in largest])),
                'to_largest_points':int(m[part,targets].sum()),'to_any_larger_points':int(m[part,larger].sum()),
                'reverse_largest_to_small_points':int(m[targets,part].sum())}
            records.append(row)
            if row['gt_fraction']<=.05:
                for dest in np.flatnonzero(m[part]):
                    if dest==part:continue
                    transition_rows.append({'object_id':item['object_id'],'category':item['category'],'gt_part':int(part),
                        'pred_part':int(dest),'wrong_points':int(m[part,dest]),'gt_source_points':total,
                        'gt_destination_points':int(counts[dest]),'destination_is_larger':bool(counts[dest]>total),
                        'destination_is_largest':bool(dest in largest)})
    assert np.array_equal(pooled,np.load(RESULTS/'XYZ/analysis/confusion_counts.npy'))
    small=[r for r in records if r['gt_fraction']<=.05]
    assert all(r['largest_size_ratio']>1 for r in small)
    write(out/'all_present_object_parts.csv',records);write(out/'small_object_parts.csv',small)
    write(out/'small_part_error_transitions.csv',transition_rows)
    groups=defaultdict(list);allgroups=defaultdict(list)
    for r in records:allgroups[(r['category'],r['part'])].append(r)
    for r in small:groups[(r['category'],r['part'])].append(r)
    bypart=[]
    for (cat,part),rows in sorted(groups.items()):
        bypart.append({'category':cat,'part':part,'all_present_instances':len(allgroups[(cat,part)]),**aggregate(rows)})
    write(out/'category_part_summary.csv',bypart)
    bycategory=[{'category':cat,**aggregate([r for r in small if r['category']==cat])} for cat in sorted({r['category'] for r in records})]
    write(out/'category_summary.csv',bycategory)
    summary={'objects':len({r['object_id'] for r in records}),'present_part_instances':len(records),
        'objects_with_small_parts':len({r['object_id'] for r in small}),
        'small_rule':'GT part points / all input points <= 0.05','small_overall':aggregate(small),
        'threshold_sensitivity':{str(t):aggregate([r for r in records if r['gt_fraction']<=t]) for t in (.01,.02,.05,.1)}}
    bins=[]
    for lo,hi in ((1,20),(21,40),(41,102),(103,204),(205,512),(513,2048)):
        bins.append({'sampled_gt_points':f'{lo}-{hi}',**aggregate([r for r in records if lo<=r['gt_points']<=hi])})
    summary['size_bins']=bins
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    active=[r for r in bycategory if r['part_instances']]
    labels=[f"{r['category']} (n={r['part_instances']})" for r in active];x=np.arange(len(active))
    axes[0].barh(x,[r['fraction_gt_to_largest'] for r in active]);axes[0].set(yticks=x,yticklabels=labels,xlabel='Fraction of small-part GT points predicted as largest part')
    axes[1].barh(x,[r['at_least_half_gt_to_largest']/r['part_instances'] for r in active]);axes[1].set(yticks=x,yticklabels=labels,xlabel='Fraction of small-part instances losing at least half to largest')
    fig.suptitle('XYZ small parts: <=5% of input points, largest defined separately per object')
    fig.savefig(out/'category_absorption.png',dpi=140);plt.close(fig)
    print(json.dumps(summary,indent=2))
    print('PARTS',json.dumps(bypart))


if __name__=='__main__':main()
