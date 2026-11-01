"""Verify whether XYZ recognizes upper strap positions better than lower ones."""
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


def main():
    out=RESULTS/'bag4_audit';out.mkdir(exist_ok=True)
    evaluation=Path(json.loads((RESULTS/'comparison.json').read_text())['evaluations']['XYZ']['directory'])
    with (evaluation/'all_predictions/manifest.csv').open(encoding='utf-8-sig') as f:
        items=[r for r in csv.DictReader(f) if r['category']=='Bag']
    records=[];pointrows=[];clouds=[]
    for item in items:
        with np.load(evaluation/'all_predictions'/item['file']) as d:
            xyz,ix,inv=np.unique(d['points'],axis=0,return_index=True,return_inverse=True)
            gt,pred=d['truth'][ix],d['prediction'][ix]
            assert np.array_equal(gt[inv],d['truth']) and np.array_equal(pred[inv],d['prediction'])
            sampledgt=d['truth'];sampledpred=d['prediction']
        strap=gt==4;correct=strap&(pred==4);wrong=strap&(pred==5)
        height=float(np.ptp(xyz[:,1]));low=float(xyz[strap,1].min());high=float(xyz[strap,1].max())
        strapheight=(xyz[:,1]-low)/(high-low)
        bodytop=float(np.quantile(xyz[gt==5,1],.95))
        distance=cKDTree(xyz[gt==5]).query(xyz)[0]/height
        row={'object_id':item['object_id'],'sampled_gt4':int((sampledgt==4).sum()),
             'sampled_pred4':int((sampledpred==4).sum()),'sampled_correct4':int(((sampledgt==4)&(sampledpred==4)).sum()),
             'unique_gt4':int(strap.sum()),'unique_correct4':int(correct.sum()),'unique_wrong4':int(wrong.sum()),
             'correct_height_median':float(np.median(strapheight[correct])) if correct.any() else None,
             'wrong_height_median':float(np.median(strapheight[wrong])) if wrong.any() else None,
             'correct_body_distance_median':float(np.median(distance[correct])) if correct.any() else None,
             'wrong_body_distance_median':float(np.median(distance[wrong])) if wrong.any() else None,
             'body_top95_at_strap_height':float((bodytop-low)/(high-low))}
        for name,mask in [('lower_half',strap&(strapheight<.5)),('upper_half',strap&(strapheight>=.5)),
                          ('below_body_top95',strap&(xyz[:,1]<=bodytop)),('above_body_top95',strap&(xyz[:,1]>bodytop))]:
            row[name+'_points']=int(mask.sum());row[name+'_correct']=int((mask&correct).sum())
        for i in np.flatnonzero(strap):
            pointrows.append({'object_id':item['object_id'],'strap_height':float(strapheight[i]),'correct':int(correct[i]),'body_distance':float(distance[i])})
        records.append(row);clouds.append((row,xyz,gt,pred))
    assert len(records)==14
    for name,rows in [('per_object.csv',records),('unique_strap_points.csv',pointrows)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    comparable=[r for r in records if r['correct_height_median'] is not None and r['wrong_height_median'] is not None]
    summary={'objects':14,'unique_strap_points':len(pointrows),'comparable_objects':len(comparable),
        'correct_points_higher_objects':sum(r['correct_height_median']>r['wrong_height_median'] for r in comparable),
        'wrong_points_closer_to_body_objects':sum(r['wrong_body_distance_median']<r['correct_body_distance_median'] for r in comparable),
        'correct_strap_height_median':float(np.median([r['strap_height'] for r in pointrows if r['correct']])),
        'wrong_strap_height_median':float(np.median([r['strap_height'] for r in pointrows if not r['correct']]))}
    for name in ('lower_half','upper_half','below_body_top95','above_body_top95'):
        n=sum(r[name+'_points'] for r in records);c=sum(r[name+'_correct'] for r in records)
        summary[name]={'points':n,'correct':c,'recall':c/n}
    valid=[r for r in records if r['lower_half_points'] and r['upper_half_points']]
    summary['upper_recall_greater_objects']=sum(r['upper_half_correct']/r['upper_half_points']>r['lower_half_correct']/r['lower_half_points'] for r in valid)
    summary['upper_recall_equal_objects']=sum(r['upper_half_correct']/r['upper_half_points']==r['lower_half_correct']/r['lower_half_points'] for r in valid)
    # Pose exception identified by inspecting all GT projections; retain it in all-object statistics.
    exception='02773838/5161d9adede671d6edc32c5c9ec9f827'
    upright=[r for r in records if r['object_id']!=exception]
    summary['visual_pose_exception']=exception
    summary['upright_only_sensitivity']={'objects':len(upright)}
    for name in ('lower_half','upper_half','below_body_top95','above_body_top95'):
        n=sum(r[name+'_points'] for r in upright);c=sum(r[name+'_correct'] for r in upright)
        summary['upright_only_sensitivity'][name]={'points':n,'correct':c,'recall':c/n}
    summary['height_quarters']=[]
    for low,high in ((0,.25),(.25,.5),(.5,.75),(.75,1.00001)):
        chosen=[r for r in pointrows if low<=r['strap_height']<high]
        summary['height_quarters'].append({'lower':low,'upper':min(high,1),'points':len(chosen),'correct':sum(r['correct'] for r in chosen),'recall':sum(r['correct'] for r in chosen)/len(chosen)})
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for start in range(0,14,3):
        cases=clouds[start:start+3];fig,axes=plt.subplots(len(cases),3,figsize=(12,3.5*len(cases)),squeeze=False,constrained_layout=True)
        for (row,xyz,gt,pred),group in zip(cases,axes):
            for ax,(labels,i,title) in zip(group,((gt,0,'GT XY'),(pred,0,'XYZ prediction XY'),(gt,2,'GT ZY'))):
                for part,color in ((5,'#94a3b8'),(4,'#e11d48')):
                    mask=labels==part;ax.scatter(xyz[mask,i],xyz[mask,1],s=8 if part==4 else 3,c=color,alpha=.65)
                ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('XYZ'[i]);ax.set_ylabel('Y')
            group[0].set_title(row['object_id'].split('/')[-1][:12]+f'\nGT4={row["sampled_gt4"]}, correct={row["sampled_correct4"]}')
        fig.suptitle('All test bags: Part4 strap red / Part5 body grey; unique sampled positions')
        fig.savefig(out/f'all_cases_{start//3+1}.png',dpi=130);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
