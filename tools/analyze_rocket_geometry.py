"""Compare unique XYZ geometry of rocket parts and their prediction errors."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/p3_20261029'


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    out=RESULTS/'rocket_xyz_audit/geometry';out.mkdir(exist_ok=True)
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    with (evaluation/'all_predictions/manifest.csv').open(encoding='utf-8-sig') as f:
        items=[r for r in csv.DictReader(f) if r['category']=='Rocket']
    rows=[];point_rows=[];clouds=[]
    for item in items:
        with np.load(evaluation/'all_predictions'/item['file']) as d:
            points,indices,inverse=np.unique(d['points'],axis=0,return_index=True,return_inverse=True)
            gt=d['truth'][indices];pred=d['prediction'][indices]
            assert np.array_equal(gt[inverse],d['truth'])
            assert np.array_equal(pred[inverse],d['prediction'])
        body=points[gt==41]
        length=float(np.ptp(points[:,0]))
        axis=np.median(body[:,1:3],axis=0)
        radius=np.linalg.norm(points[:,1:3]-axis,axis=1)
        reference=float(np.quantile(radius[gt==41],.95))
        radial=radius/reference
        axial=(points[:,0]-points[:,0].min())/length
        distance=cKDTree(body).query(points)[0]/length
        inside=(points[:,0]>=body[:,0].min())&(points[:,0]<=body[:,0].max())
        for part in (42,43):
            mask=gt==part;wrong=mask&(pred==41);correct=mask&(pred==part)
            row={'object_id':item['object_id'],'part':part,'unique_points':int(mask.sum()),
                 'wrong_to_body':int(wrong.sum()),'unique_recall':float(correct.sum()/mask.sum()),
                 'within_body_axial_span':float(inside[mask].mean()),
                 'within_body_radius95':float((radial[mask]<=1).mean()),
                 'within_body_axial_and_radius95':float((inside[mask]&(radial[mask]<=1)).mean())}
            for label,m in [('all',mask),('wrong',wrong),('correct',correct)]:
                for key,values in [('axial',axial),('radial',radial),('body_distance',distance)]:
                    row[f'{label}_{key}_median']=float(np.median(values[m])) if m.any() else None
            for threshold in (.01,.02,.05):
                near=mask&(distance<=threshold);far=mask&(distance>threshold)
                for label,m in [('near',near),('far',far)]:
                    row[f'{label}_{threshold}_points']=int(m.sum())
                    row[f'{label}_{threshold}_wrong']=int((m&(pred==41)).sum())
            rows.append(row)
            for idx in np.flatnonzero(mask):
                point_rows.append({'object_id':item['object_id'],'gt':part,'prediction':int(pred[idx]),
                    'axial_fraction':float(axial[idx]),'radius_over_body95':float(radial[idx]),
                    'distance_to_body_over_length':float(distance[idx])})
        clouds.append((item['object_id'],axial,radial,gt,pred))
    write(out/'per_object_geometry.csv',rows);write(out/'unique_part_points.csv',point_rows)
    summary={}
    for part in (42,43):
        selected=[r for r in rows if r['part']==part]
        points=[r for r in point_rows if r['gt']==part]
        s={'objects':len(selected),'unique_part_points':len(points),
           'wrong_closer_to_body_objects':sum(r['wrong_body_distance_median']<r['correct_body_distance_median'] for r in selected if r['wrong_body_distance_median'] is not None and r['correct_body_distance_median'] is not None),
           'comparable_wrong_correct_objects':sum(r['wrong_body_distance_median'] is not None and r['correct_body_distance_median'] is not None for r in selected),
           'object_median_fraction_within_body_radius95':float(np.median([r['within_body_radius95'] for r in selected])),
           'object_median_fraction_within_body_axial_span':float(np.median([r['within_body_axial_span'] for r in selected]))}
        for label,chosen in [('wrong',[r for r in points if r['prediction']==41]),('correct',[r for r in points if r['prediction']==part])]:
            s[label]={k:float(np.median([r[k] for r in chosen])) for k in ('axial_fraction','radius_over_body95','distance_to_body_over_length')}
        for threshold in (.01,.02,.05):
            s[str(threshold)]={}
            for label in ('near','far'):
                n=sum(r[f'{label}_{threshold}_points'] for r in selected);w=sum(r[f'{label}_{threshold}_wrong'] for r in selected)
                s[str(threshold)][label]={'points':n,'wrong':w,'error_rate':w/n if n else None}
        summary[str(part)]=s
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    colors={41:'#94a3b8',42:'#f97316',43:'#2563eb'}
    for start in range(0,len(clouds),3):
        fig,axes=plt.subplots(3,2,figsize=(12,10),constrained_layout=True)
        for (identity,x,r,gt,pred),group in zip(clouds[start:start+3],axes):
            for ax,labels,title in zip(group,(gt,pred),('GT','XYZ prediction')):
                for part in (41,42,43):
                    m=labels==part;ax.scatter(x[m],r[m],s=6,c=colors[part],alpha=.6)
                ax.axhline(1,color='black',linestyle='--',alpha=.4)
                ax.set(xlabel='Axial position / full rocket X span',ylabel='Radius / body radius 95th percentile',title=identity.split('/')[-1][:12]+' '+title)
        fig.suptitle('Unique sampled positions: body grey / fins orange / nose blue\nBody axis estimated from median GT-body Y,Z; dashed radius is a reference, not a semantic boundary')
        fig.savefig(out/f'axial_radial_{start//3+1}.png',dpi=130);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
