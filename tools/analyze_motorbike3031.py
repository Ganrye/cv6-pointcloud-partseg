"""Inspect XYZ confusion between motorbike Parts 30, 31 and 35."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def expanded_statistics(out, records, matrix):
    summaries = {}
    for part in (30,31,35):
        def values(key):
            return np.array([r[key] for r in records],dtype=float)
        def quantiles(v):
            return dict(zip(('min','q25','median','q75','max'),map(float,np.quantile(v,[0,.25,.5,.75,1]))))
        size=values(f'gt_{part}')
        recall=values(f'recall_{part}')
        fp=values(f'false_positive_{part}')
        fn=size-values(f'{part}_to_{part}')
        s={'sampled_points':quantiles(size),'unique_sampled_positions':quantiles(values(f'unique_{part}')),
           'raw_points':quantiles(values(f'raw_{part}')),
           'iou':quantiles(values(f'iou_{part}')),'point_recall_per_object':quantiles(recall),
           'point_precision_per_object_predicted_only':quantiles(values(f'precision_{part}')[values(f'pred_{part}')>0]),
           'completely_unpredicted':int(sum(values(f'pred_{part}')==0)),
           'iou_below_60':int(sum(values(f'iou_{part}')<.6)),
           'fp_greater_than_fn_objects':int(sum(fp>fn)),
           'pooled_fn':int(fn.sum()),'pooled_fp':int(fp.sum())}
        if part!=35:
            loss=values(f'{part}_to_35')/size
            s['fraction_lost_to_body']=quantiles(loss)
            s['lost_to_body_thresholds']={str(t):int(sum(loss>=t)) for t in (.1,.25,.5,.75,1.)}
            s['body_iou_at_least_80_while_part_iou_below_60']=int(sum((values('iou_35')>=.8)&(values(f'iou_{part}')<.6)))
            s['body_fp_share_of_part_predictions']=int(matrix[35,part])/int(matrix[:,part].sum())
            s['body_share_of_part_false_positives']=int(matrix[35,part])/int(matrix[:,part].sum()-matrix[part,part])
            s['body_fp_exceeds_part_to_body_objects']=int(sum(values(f'35_to_{part}')>values(f'{part}_to_35')))
            median=np.median(size)
            s['sample_size_groups']=[]
            for name,mask in [('at_or_below_median',size<=median),('above_median',size>median)]:
                s['sample_size_groups'].append({'group':name,'cutoff':float(median),'objects':int(sum(mask)),
                    'mean_iou':float(values(f'iou_{part}')[mask].mean()),'mean_fraction_to_body':float(loss[mask].mean())})
        summaries[str(part)]=s
    (out/'expanded_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for col,part in enumerate((30,31)):
        size=np.array([r[f'gt_{part}'] for r in records])
        loss=np.array([r[f'{part}_to_35']/r[f'gt_{part}'] for r in records])
        axes[0,col].scatter(size,loss,alpha=.7)
        axes[0,col].set(xlabel=f'GT Part {part} sampled points',ylabel='Fraction predicted as body 35',ylim=(-.03,1.03))
        axes[1,col].scatter([r[f'{part}_to_35'] for r in records],[r[f'35_to_{part}'] for r in records],alpha=.7)
        limit=max(max(r[f'{part}_to_35'],r[f'35_to_{part}']) for r in records)
        axes[1,col].plot([0,limit],[0,limit],linestyle='--',color='grey')
        axes[1,col].set(xlabel=f'GT {part} to body (points)',ylabel=f'GT body to {part} (points)')
    fig.suptitle('All 51 test motorbikes: small-part loss and reverse confusion')
    fig.savefig(out/'all_object_statistics.png',dpi=140);plt.close(fig)
    print(json.dumps(summaries,indent=2))


def main():
    out = RESULTS / 'motorbike3031_audit'
    out.mkdir(exist_ok=True)
    evaluation = Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    items = [r for r in read(evaluation/'all_predictions/manifest.csv') if r['category']=='Motorbike']
    matrix = np.zeros((50, 50), dtype=np.int64)
    records, clouds = [], {}
    for item in items:
        with np.load(evaluation/'all_predictions'/item['file']) as data:
            gt, pred, points = (data[k] for k in ('truth', 'prediction', 'points'))
            m = np.bincount(gt.astype(int)*50+pred.astype(int), minlength=2500).reshape(50,50)
            matrix += m
            row = {'object_id':item['object_id']}
            raw=np.loadtxt(ROOT/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'/(item['object_id']+'.txt'),dtype=np.float32)
            for i in (30,31,35):
                row[f'gt_{i}'] = int(m[i].sum())
                row[f'raw_{i}'] = int((raw[:,-1].astype(int)==i).sum())
                row[f'unique_{i}'] = len(np.unique(points[gt==i],axis=0))
                row[f'pred_{i}'] = int(m[:,i].sum())
                row[f'false_positive_{i}'] = int(m[:,i].sum()-m[i,i])
                row[f'recall_{i}'] = float(m[i,i]/m[i].sum())
                row[f'precision_{i}'] = float(m[i,i]/m[:,i].sum()) if m[:,i].sum() else 0.
                row[f'iou_{i}'] = float(m[i,i]/(m[i].sum()+m[:,i].sum()-m[i,i]))
                for j in (30,31,35):
                    row[f'{i}_to_{j}'] = int(m[i,j])
            records.append(row)
            clouds[item['object_id']] = (points.copy(),gt.copy(),pred.copy())
    assert len(records)==51
    reference = np.load(RESULTS/'XYZ/analysis/confusion_counts.npy')
    assert np.array_equal(matrix[30:36], reference[30:36])
    expanded_statistics(out,records,matrix)
    with (out/'per_object.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    np.savetxt(out/'full_confusion_30_to_35.csv',matrix[30:36,30:36],fmt='%d',delimiter=',',header='pred30,pred31,pred32,pred33,pred34,pred35',comments='')
    for i,j in ((30,35),(31,35),(35,30),(35,31),(30,31),(31,30)):
        print(f'{i}->{j}: points={matrix[i,j]}, affected_objects={sum(r[f"{i}_to_{j}"]>0 for r in records)}')
    selected=[]
    for part in (30,31):
        ordered=sorted(records,key=lambda r:r[f'iou_{part}'])
        for row in (ordered[0],ordered[len(ordered)//2],ordered[-1]):
            if row not in selected:selected.append(row)
    for page,start in enumerate(range(0,len(selected),3),1):
        cases=selected[start:start+3]
        fig,axes=plt.subplots(len(cases),3,figsize=(14,3.5*len(cases)),squeeze=False,constrained_layout=True)
        colors={30:'#2563eb',31:'#f97316',35:'#94a3b8'}
        for row,group in zip(cases,axes):
            points,gt,pred=clouds[row['object_id']]
            for ax,labels,title in zip(group,(gt,gt,pred),('GT whole X-Y','GT local X-Y','XYZ prediction local X-Y')):
                focus=points[np.isin(gt,[30,31])]
                lo=focus[:,:2].min(0)-.04;hi=focus[:,:2].max(0)+.04
                ax.scatter(points[:,0],points[:,1],c=[colors.get(int(p),'#e9d5ff') for p in labels],s=5,alpha=.65)
                if 'local' in title:ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])
                ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('X');ax.set_ylabel('Y')
            group[0].set_title(f'{row["object_id"].split("/")[-1][:12]} | IoU30={row["iou_30"]:.2f}, IoU31={row["iou_31"]:.2f}')
        fig.suptitle('Part30 blue / Part31 orange / Part35 grey; others pale purple\nSelected worst, median and best IoU cases for Parts 30 and 31; sampled input points')
        fig.savefig(out/f'cases_{page}.png',dpi=140);plt.close(fig)


if __name__=='__main__':
    main()
