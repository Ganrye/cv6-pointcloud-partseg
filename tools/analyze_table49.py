"""Audit Table Part49 score definitions and inspect GT regions."""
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
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    out=RESULTS/'table49_audit';out.mkdir(exist_ok=True)
    rows=[r for r in read(RESULTS/'XYZ/analysis/per_shape_parts.csv') if r['category']=='Table' and r['part']=='49']
    present=[r for r in rows if int(r['gt_points'])>0]
    bins=[]
    for low,high in ((1,10),(11,50),(51,200),(201,2048)):
        g=[r for r in present if low<=int(r['gt_points'])<=high]
        bins.append({'gt_count_range':f'{low}-{high}','objects':len(g),'gt_points':sum(int(r['gt_points']) for r in g),
            'mean_iou':float(np.mean([float(r['iou']) for r in g])),'unpredicted':sum(int(r['pred_points'])==0 for r in g)})
    (out/'size_bins.json').write_text(json.dumps(bins,indent=2),encoding='utf-8')
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    manifest={r['object_id']:r for r in read(evaluation/'all_predictions/manifest.csv')}
    chosen=[]
    for n in (5,70,300,1100,1600):
        chosen.append(min(present,key=lambda r:abs(int(r['gt_points'])-n)))
    best=max(present,key=lambda r:float(r['iou']))
    if best not in chosen:chosen.append(best)
    with (out/'selected_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(chosen)
    for start in range(0,len(chosen),3):
        fig,axes=plt.subplots(3,3,figsize=(12,10),constrained_layout=True)
        for row,group in zip(chosen[start:start+3],axes):
            with np.load(evaluation/'all_predictions'/manifest[row['object_id']]['file']) as d:
                points,gt,pred=(d[k] for k in ('points','truth','prediction'))
                for ax,(labels,i,j,title) in zip(group,((gt,0,1,'GT XY'),(gt,2,1,'GT ZY'),(pred,0,1,'XYZ prediction XY'))):
                    for part,color in ((47,'#94a3b8'),(48,'#2563eb'),(49,'#e11d48')):
                        m=labels==part;ax.scatter(points[m,i],points[m,j],c=color,s=12 if part==49 else 4,alpha=.65)
                    ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('XYZ'[i]);ax.set_ylabel('XYZ'[j])
                group[0].set_title(f'{row["object_id"].split("/")[-1][:12]} | GT49={row["gt_points"]}\nPart49 IoU={float(row["iou"]):.3f}')
        fig.suptitle('GT47 grey / GT48 blue / GT49 red; selected by GT49 count plus best IoU')
        fig.savefig(out/f'cases_{start//3+1}.png',dpi=130);plt.close(fig)
    print(json.dumps(bins,indent=2))


if __name__=='__main__':main()
