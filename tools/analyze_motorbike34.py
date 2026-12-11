"""Audit GT Part 34 in every test motorbike and inspect multiple full-cloud patches."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.analysis.analyze_results import write_table
from data_utils.ShapeNetDataLoader import pc_normalize


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def distribution(values):
    return {'n':len(values),'min':int(np.min(values)),'q25':float(np.quantile(values,.25)),
            'median':float(np.median(values)),'q75':float(np.quantile(values,.75)),
            'max':int(np.max(values)),'mean':float(np.mean(values))}


def draw_cases(out, cases, filename='multiple_gt34_cases.png'):
    colors={30:'#2563eb',31:'#f97316',32:'#16a34a',33:'#a855f7',34:'#e11d48',35:'#94a3b8'}
    fig, axes=plt.subplots(len(cases),3,figsize=(14,3*len(cases)),constrained_layout=True,squeeze=False)
    for (row,xyz,labels), group in zip(cases,axes):
        target=xyz[labels==34]
        center=target.mean(0)
        half=max(.10,float(np.max(np.abs(target-center)))*1.15)
        local=np.max(np.abs(xyz-center),axis=1)<=half
        for ax,(i,j,title,close) in zip(group,[(0,1,'Whole cloud X-Y',False),(0,1,'Local X-Y',True),(2,1,'Local Z-Y',True)]):
            keep=local if close else np.ones(len(xyz),dtype=bool)
            ax.scatter(xyz[keep,i],xyz[keep,j],c=[colors[int(p)] for p in labels[keep]],s=8 if close else 2,alpha=.45,rasterized=True)
            ax.scatter(target[:,i],target[:,j],c='#e11d48',s=28 if close else 15,edgecolors='black',linewidths=.2,zorder=5)
            if close:
                ax.set_xlim(center[i]-half,center[i]+half)
                ax.set_ylim(center[j]-half,center[j]+half)
            ax.set_aspect('equal',adjustable='box')
            ax.set_xlabel('XYZ'[i]);ax.set_ylabel('XYZ'[j]);ax.grid(alpha=.12)
            ax.set_title(title,fontsize=9)
        group[0].set_title(f"{row['object_id'].split('/')[-1][:12]} | raw34={row['raw_part34_points']} | "
                           f"sampled={row['sampled_part34_points']} / unique={row['sampled_unique_xyz']}\n"
                           f"XYZ IoU={row['xyz_iou']:.3f}; correct34={row['xyz_correct_part34_points']}",fontsize=10)
    fig.suptitle('GT Part 34 (red): multiple motorbikes, full raw clouds and enlarged patches\n'
                 'Selected by sampled point-count quantiles plus best XYZ IoU; local panels use per-object zoom.',fontsize=12)
    fig.savefig(out/filename,dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/p3_20261029')
    parser.add_argument('--data',type=Path,default=ROOT/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
    args=parser.parse_args()
    out=args.results/'motorbike34_audit'
    out.mkdir(exist_ok=True)
    metadata=json.loads((args.results/'comparison.json').read_text(encoding='utf-8'))
    evaluation=Path(metadata['evaluations']['XYZ']['directory'])
    manifest=[r for r in read_csv(evaluation/'all_predictions/manifest.csv') if r['category']=='Motorbike']
    expected={r['object_id']:r for r in read_csv(args.results/'XYZ/analysis/per_shape_parts.csv') if r['category']=='Motorbike' and int(r['part'])==34}
    records=[]
    clouds={}
    for item in manifest:
        identity=item['object_id']
        raw=np.loadtxt(args.data/(identity+'.txt'),dtype=np.float32)
        raw_xyz=pc_normalize(raw[:,:3].copy()); raw_gt=raw[:,-1].astype(int)
        with np.load(evaluation/'all_predictions'/item['file'],allow_pickle=False) as data:
            points,gt,pred=(data[key] for key in ('points','truth','prediction'))
            mask=gt==34
            count=int(mask.sum());correct=int((pred[mask]==34).sum());pred_count=int((pred==34).sum())
            assert count==int(expected[identity]['gt_points'])
            union=count+pred_count-correct
            iou=correct/union if union else 1.
            assert abs(iou-float(expected[identity]['iou']))<1e-10
            unique=len(np.unique(points[mask],axis=0))
            wrong35=int((pred[mask]==35).sum())
        target=raw_xyz[raw_gt==34]
        row={'object_id':identity,'raw_cloud_points':len(raw),'raw_part34_points':len(target),
             'raw_unique_part34_xyz':len(np.unique(target,axis=0)),
             'raw_part34_fraction':len(target)/len(raw),
             'sampled_part34_points':count,'sampled_part34_fraction':count/len(gt),
             'sampled_unique_xyz':unique,'xyz_pred_part34_points':pred_count,
             'xyz_correct_part34_points':correct,'xyz_gt34_to_part35':wrong35,'xyz_iou':iou,
             'sampled_gt_present':count>0,'completely_unpredicted':count>0 and pred_count==0,
             'zero_overlap':count>0 and correct==0,
             'raw_present_but_sample_absent':len(target)>0 and count==0}
        for k in range(3):
            row['centroid_'+'xyz'[k]]=float(target[:,k].mean()) if len(target) else None
            row['extent_'+'xyz'[k]]=float(np.ptp(target[:,k])) if len(target) else None
        records.append(row)
        clouds[identity]=(raw_xyz,raw_gt)
    records.sort(key=lambda r:(r['sampled_part34_points'],r['object_id']))
    write_table(out/'all_test_motorbikes.csv',records,list(records[0]))
    present=[r for r in records if r['sampled_gt_present']]
    raw_present=[r for r in records if r['raw_part34_points']>0]
    summary={'test_motorbikes':len(records),'raw_part34_present':len(raw_present),
             'sampled_part34_present':len(present),
             'raw_present_but_sample_absent':sum(r['raw_present_but_sample_absent'] for r in records),
             'raw_part34_points_when_present':distribution([r['raw_part34_points'] for r in raw_present]),
             'sampled_part34_points_when_present':distribution([r['sampled_part34_points'] for r in present]),
             'sampled_unique_xyz_when_present':distribution([r['sampled_unique_xyz'] for r in present]),
             'xyz_completely_unpredicted':sum(r['completely_unpredicted'] for r in present),
             'xyz_zero_overlap':sum(r['zero_overlap'] for r in present),
             'xyz_mean_part_iou_when_present':float(np.mean([r['xyz_iou'] for r in present])),
             'gt34_points':sum(r['sampled_part34_points'] for r in records),
             'gt34_wrong_points':sum(r['sampled_part34_points']-r['xyz_correct_part34_points'] for r in records),
             'gt34_to_part35':sum(r['xyz_gt34_to_part35'] for r in records)}
    bins=[]
    for label,low,high in [('1-10',1,10),('11-20',11,20),('21-32',21,32),('33-64',33,64),('65+',65,float('inf'))]:
        items=[r for r in present if low<=r['sampled_part34_points']<=high]
        bins.append({'sampled_gt34_points':label,'objects':len(items),
                     'completely_unpredicted':sum(r['completely_unpredicted'] for r in items),
                     'zero_overlap':sum(r['zero_overlap'] for r in items),
                     'mean_part_iou':float(np.mean([r['xyz_iou'] for r in items])) if items else None})
    summary['sample_size_bins']=bins
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    write_table(out/'sample_size_bins.csv',bins,list(bins[0]))
    indices=sorted(set([round(q*(len(present)-1)) for q in (0,.2,.4,.6,.8,1)]))
    selected=[present[i] for i in indices]
    best=max(present,key=lambda r:r['xyz_iou'])
    if best not in selected:
        selected.append(best)
    write_table(out/'selected_cases.csv',selected,list(records[0]))
    draw_cases(out,[(r,*clouds[r['object_id']]) for r in selected])
    for start in range(0,len(selected),3):
        draw_cases(out,[(r,*clouds[r['object_id']]) for r in selected[start:start+3]],
                   filename=f'case_page_{start//3+1}.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    x=np.arange(len(present))
    axes[0].bar(x,[r['sampled_part34_points'] for r in present],label='Sampled GT34')
    axes[0].bar(x,[r['sampled_unique_xyz'] for r in present],label='Unique sampled XYZ',alpha=.7)
    axes[0].set(xlabel='GT-present motorbikes sorted by sampled count',ylabel='Points',title='Part 34 sampling and duplicates')
    axes[0].legend()
    axes[1].scatter([r['sampled_part34_points'] for r in present],[r['xyz_iou'] for r in present],s=30)
    axes[1].set(xlabel='Sampled GT34 points',ylabel='XYZ part IoU',ylim=(-.02,1.02),title='Count alone does not determine performance')
    fig.savefig(out/'count_and_iou.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2))
    print('selected',[(r['object_id'].split('/')[-1][:12],r['sampled_part34_points'],r['xyz_iou']) for r in selected])


if __name__=='__main__':
    main()
