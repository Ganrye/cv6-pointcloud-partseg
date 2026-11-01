"""Audit XYZ errors for all 12 test rockets, Parts 41--43."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    out=RESULTS/'rocket_xyz_audit';out.mkdir(exist_ok=True)
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    items=[r for r in read(evaluation/'all_predictions/manifest.csv') if r['category']=='Rocket']
    rows=[];clouds={};matrix=np.zeros((50,50),dtype=np.int64)
    for item in items:
        with np.load(evaluation/'all_predictions'/item['file']) as d:
            points,gt,pred=(d[k] for k in ('points','truth','prediction'))
            m=np.bincount(gt.astype(int)*50+pred.astype(int),minlength=2500).reshape(50,50)
            matrix+=m
            raw=np.loadtxt(ROOT/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'/(item['object_id']+'.txt'))
            row={'object_id':item['object_id']}
            for i in (41,42,43):
                total=int(m[i].sum());correct=int(m[i,i]);predicted=int(m[:,i].sum())
                assert total>0
                row.update({f'gt_{i}':total,f'raw_{i}':int((raw[:,-1].astype(int)==i).sum()),
                    f'unique_{i}':len(np.unique(points[gt==i],axis=0)),f'pred_{i}':predicted,
                    f'fn_{i}':total-correct,f'fp_{i}':predicted-correct,
                    f'iou_{i}':correct/(total+predicted-correct),f'recall_{i}':correct/total})
                for j in (41,42,43):row[f'{i}_to_{j}']=int(m[i,j])
            rows.append(row);clouds[item['object_id']]=(points.copy(),gt.copy(),pred.copy())
    assert len(rows)==12
    reference=np.load(RESULTS/'XYZ/analysis/confusion_counts.npy')
    assert np.array_equal(matrix[41:44],reference[41:44])
    with (out/'per_object.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for i in (41,42,43):
        def quantile(key):
            return dict(zip(('min','median','max'),map(float,np.quantile([r[key] for r in rows],[0,.5,1]))))
        s={'raw_points':quantile(f'raw_{i}'),'sampled_points':quantile(f'gt_{i}'),
           'unique_points':quantile(f'unique_{i}'),'mean_iou':float(np.mean([r[f'iou_{i}'] for r in rows])),
           'iou_below_60':sum(r[f'iou_{i}']<.6 for r in rows),'unpredicted':sum(r[f'pred_{i}']==0 for r in rows),
           'fn':sum(r[f'fn_{i}'] for r in rows),'fp':sum(r[f'fp_{i}'] for r in rows),
           'fp_exceeds_fn_objects':sum(r[f'fp_{i}']>r[f'fn_{i}'] for r in rows)}
        if i!=41:
            s['fraction_to_body']=quantile(f'{i}_to_41')
            s['fraction_to_body']={k:float(v) for k,v in zip(('min','median','max'),np.quantile([r[f'{i}_to_41']/r[f'gt_{i}'] for r in rows],[0,.5,1]))}
            s['to_body_thresholds']={str(t):sum(r[f'{i}_to_41']/r[f'gt_{i}']>=t for r in rows) for t in (.25,.5,.75,1.)}
            s['reverse_to_body_affected']={f'{i}_to_41':sum(r[f'{i}_to_41']>0 for r in rows),f'41_to_{i}':sum(r[f'41_to_{i}']>0 for r in rows)}
        summary[str(i)]=s
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    ordered=sorted(rows,key=lambda r:r['iou_42'])
    colors={41:'#94a3b8',42:'#f97316',43:'#2563eb'}
    for start in range(0,12,3):
        fig,axes=plt.subplots(3,4,figsize=(12,10),constrained_layout=True)
        for row,group in zip(ordered[start:start+3],axes):
            points,gt,pred=clouds[row['object_id']]
            for ax,(labels,i,j,title) in zip(group,((gt,0,1,'GT XY'),(pred,0,1,'XYZ prediction XY'),(gt,2,1,'GT ZY'),(pred,2,1,'XYZ prediction ZY'))):
                ax.scatter(points[:,i],points[:,j],c=[colors[int(p)] for p in labels],s=5,alpha=.65)
                ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('XYZ'[i]);ax.set_ylabel('XYZ'[j])
            group[0].set_title(row['object_id'].split('/')[-1][:12]+f'\nIoU42={row["iou_42"]:.2f}, IoU43={row["iou_43"]:.2f}')
        fig.suptitle('All test rockets: GT41 body grey / GT42 fins orange / GT43 nose blue\nSorted by XYZ Part42 IoU; paired panels use the same sampled points')
        fig.savefig(out/f'all_cases_{start//3+1}.png',dpi=130);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
