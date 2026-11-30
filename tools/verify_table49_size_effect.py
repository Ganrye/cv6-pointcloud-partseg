"""Verify the association between GT49 size and XYZ prediction omission."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def describe(rows):
    n=len(rows)
    gt=sum(r['gt_points'] for r in rows);hit=sum(r['intersection'] for r in rows)
    return {'objects':n,'unpredicted':sum(r['pred_points']==0 for r in rows),
        'zero_overlap':sum(r['intersection']==0 for r in rows),
        'mean_iou':float(np.mean([r['iou'] for r in rows])),
        'mean_recall':float(np.mean([r['intersection']/r['gt_points'] for r in rows])),
        'pooled_recall':hit/gt,'gt_points':gt,
        'wrong_to_47':sum(r['wrong_to_47'] for r in rows),
        'wrong_to_48':sum(r['wrong_to_48'] for r in rows)}


def main():
    out=RESULTS/'table49_audit';out.mkdir(exist_ok=True)
    source=[r for r in read(RESULTS/'XYZ/analysis/per_shape_parts.csv') if r['category']=='Table' and r['part']=='49']
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    manifest={r['object_id']:r for r in read(evaluation/'all_predictions/manifest.csv')}
    rows=[]
    for original in source:
        if int(original['gt_points'])==0:continue
        r={'object_id':original['object_id']}
        for key in ('gt_points','pred_points','intersection','union'):r[key]=int(original[key])
        r['iou']=float(original['iou'])
        with np.load(evaluation/'all_predictions'/manifest[r['object_id']]['file']) as d:
            gt,pred=d['truth'],d['prediction'];mask=gt==49
            assert int(mask.sum())==r['gt_points']
            assert int((pred==49).sum())==r['pred_points']
            assert int((mask&(pred==49)).sum())==r['intersection']
            r['unique_gt_positions']=len(np.unique(d['points'][mask],axis=0))
            for label in (47,48):r[f'wrong_to_{label}']=int((mask&(pred==label)).sum())
            assert r['intersection']+r['wrong_to_47']+r['wrong_to_48']==r['gt_points']
        rows.append(r)
    assert len(source)==848 and len(rows)==316
    summary={'all_tables':848,'gt49_present':316,'gt49_absent':532,'all_present':describe(rows)}
    summary['size_bins']=[]
    for lo,hi in ((1,10),(11,50),(51,200),(201,2048)):
        summary['size_bins'].append({'size_range':f'{lo}-{hi}',**describe([r for r in rows if lo<=r['gt_points']<=hi])})
    summary['threshold_sensitivity']=[]
    for threshold in (50,100,200,400):
        summary['threshold_sensitivity'].append({'threshold':threshold,
            'small':describe([r for r in rows if r['gt_points']<=threshold]),
            'large':describe([r for r in rows if r['gt_points']>threshold])})
    predicted=[r for r in rows if r['pred_points']>0]
    summary['predicted_only_diagnostic']=describe(predicted)
    summary['spearman_size_iou']=float(spearmanr([r['gt_points'] for r in rows],[r['iou'] for r in rows]).statistic)
    summary['spearman_unique_size_iou']=float(spearmanr([r['unique_gt_positions'] for r in rows],[r['iou'] for r in rows]).statistic)
    assert abs(summary['all_present']['mean_iou']-len(predicted)/len(rows)*summary['predicted_only_diagnostic']['mean_iou'])<1e-12
    with (out/'size_effect_per_object.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'size_effect_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    axes[0].scatter([r['gt_points'] for r in rows],[r['iou'] for r in rows],alpha=.5,s=14)
    axes[0].set(xlabel='GT49 sampled points (log scale)',ylabel='XYZ Part49 IoU',xscale='log',ylim=(-.02,1.02))
    bins=summary['size_bins'];labels=[r['size_range'] for r in bins]
    omission=[r['unpredicted']/r['objects'] for r in bins]
    axes[1].bar(labels,omission)
    for i,r in enumerate(bins):axes[1].text(i,omission[i]+.015,f'{r["unpredicted"]}/{r["objects"]}',ha='center')
    axes[1].set(xlabel='GT49 sampled point count',ylabel='Completely unpredicted fraction',ylim=(0,1.13))
    fig.suptitle('All 316 GT49-present tables: size and XYZ omission')
    fig.savefig(out/'size_effect.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
