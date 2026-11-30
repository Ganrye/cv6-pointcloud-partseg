"""Check paired gains, geometric normal cues and normal-quality hypotheses."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_utils.ShapeNetDataLoader import pc_normalize, EVAL_SAMPLING_METHOD
RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def median(v):return float(np.median(v)) if len(v) else None


def main():
    out=RESULTS/'normal_hypothesis_checks';out.mkdir(exist_ok=True)
    evaluations=json.loads((RESULTS/'comparison.json').read_text())['evaluations']
    dirs={k:Path(evaluations[k]['directory']) for k in ('XYZ','XYZ_normals')}
    manifests={k:{r['object_id']:r for r in read(v/'all_predictions/manifest.csv')} for k,v in dirs.items()}
    large={r['object_id'] for r in read(RESULTS/'normal_regressions/all_large_regressions.csv')}
    pointrows=[];quality=[];objectgroups=[];allnorms=[]
    confusion={k:np.zeros((50,50),dtype=np.int64) for k in dirs}
    for identity,item in manifests['XYZ'].items():
        cat=item['category']
        if cat not in ('Bag','Motorbike','Lamp'):continue
        raw=np.loadtxt(ROOT/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'/(identity+'.txt'),dtype=np.float32)
        fullxyz=pc_normalize(raw[:,:3].copy())
        rawgt=raw[:,-1].astype(int)
        normals=raw[:,3:6];norm=np.linalg.norm(normals,axis=1)
        assert np.isfinite(raw).all() and np.all(norm>0)
        allnorms.extend(norm.tolist());unit=normals/norm[:,None]
        seed=int.from_bytes(hashlib.sha256(f'{EVAL_SAMPLING_METHOD}|42|{identity}'.encode()).digest()[:4],'little')
        choice=np.random.RandomState(seed).choice(len(raw),2048,replace=True)
        data={}
        for k,directory in dirs.items():
            with np.load(directory/'all_predictions'/manifests[k][identity]['file']) as d:
                data[k]={key:d[key].copy() for key in ('points','truth','prediction')}
                assert np.array_equal(d['points'],fullxyz[choice]) and np.array_equal(d['truth'],rawgt[choice])
                if cat=='Motorbike':confusion[k]+=np.bincount(d['truth'].astype(int)*50+d['prediction'].astype(int),minlength=2500).reshape(50,50)
        a,b=data['XYZ'],data['XYZ_normals']
        xyz,indices=np.unique(a['points'],axis=0,return_index=True)
        gt=a['truth'][indices];pa=a['prediction'][indices];pb=b['prediction'][indices]
        ns=unit[choice[indices]]
        neighbors=cKDTree(fullxyz).query(xyz,k=16)[1]
        local=fullxyz[neighbors];local=local-local.mean(axis=1,keepdims=True)
        covariance=np.einsum('nki,nkj->nij',local,local)/16
        eigenvalues,eigenvectors=np.linalg.eigh(covariance)
        fit=np.abs(np.einsum('ni,ni->n',ns,eigenvectors[:,:,0]))
        angle=np.degrees(np.arccos(np.clip(fit,0,1)))
        dots=np.einsum('ni,nki->nk',ns,unit[neighbors[:,1:]])
        coherence=np.mean(np.abs(dots),axis=1)
        signed=np.mean(dots,axis=1)
        good=(pa==gt);normalgood=(pb==gt)
        for label,mask in [('all',np.ones(len(xyz),bool)),('new_wrong',good&~normalgood),('fixed',~good&normalgood),('both_correct',good&normalgood),('both_wrong',~good&~normalgood)]:
            if not mask.any():continue
            quality.append({'object_id':identity,'category':cat,'large_regression':identity in large,'group':label,'positions':int(mask.sum()),
                'pca_normal_angle_median_degrees':median(angle[mask]),'abs_neighbor_dot_median':median(coherence[mask]),
                'signed_neighbor_dot_median':median(signed[mask]),'pca_angle_above30_fraction':float((angle[mask]>30).mean())})
        if cat not in ('Bag','Motorbike'):continue
        part=4 if cat=='Bag' else 33
        mask=gt==part
        if not mask.any():continue
        other=cKDTree(fullxyz[rawgt!=part]);distance,nearidx=other.query(xyz[mask])
        othernormal=unit[rawgt!=part][nearidx]
        contrast=np.degrees(np.arccos(np.clip(np.abs(np.sum(ns[mask]*othernormal,axis=1)),0,1)))
        height=(xyz[:,1]-xyz[mask,1].min())/max(float(np.ptp(xyz[mask,1])),1e-9)
        for j,i in enumerate(np.flatnonzero(mask)):
            pointrows.append({'object_id':identity,'category':cat,'part':part,'xyz_pred':int(pa[i]),'normal_pred':int(pb[i]),
                'strap_relative_height':float(height[i]) if cat=='Bag' else '',
                'below_body_top95':bool(xyz[i,1]<=np.quantile(xyz[gt==5,1],.95)) if cat=='Bag' else '',
                'distance_to_other':float(distance[j]),'normal_contrast_degrees':float(contrast[j]),
                'pca_fit_angle_degrees':float(angle[i]),'neighbor_abs_dot':float(coherence[i]),'neighbor_signed_dot':float(signed[i])})
        for name,m in [('all',mask),('lower_half',mask&(height<.5)),('upper_half',mask&(height>=.5))] if cat=='Bag' else [('all',mask)]:
            objectgroups.append({'object_id':identity,'category':cat,'group':name,'points':int(m.sum()),
                'xyz_correct':int((m&good).sum()),'normal_correct':int((m&normalgood).sum()),
                'fixed':int((m&~good&normalgood).sum()),'new_wrong':int((m&good&~normalgood).sum())})
    write(out/'unique_target_points.csv',pointrows);write(out/'per_object_region_quality.csv',quality);write(out/'paired_height_counts.csv',objectgroups)
    summary={'normal_length_raw':{'points':len(allnorms),'min':min(allnorms),'median':median(allnorms),'max':max(allnorms),'fraction_deviation_above_1pct':float(np.mean(np.abs(np.array(allnorms)-1)>.01))}}
    for cat,part in [('Bag',4),('Motorbike',33)]:
        selected=[r for r in pointrows if r['category']==cat]
        summary[cat]={}
        for label,fn in [('both_correct',lambda r:r['xyz_pred']==part and r['normal_pred']==part),('fixed',lambda r:r['xyz_pred']!=part and r['normal_pred']==part),('new_wrong',lambda r:r['xyz_pred']==part and r['normal_pred']!=part),('both_wrong',lambda r:r['xyz_pred']!=part and r['normal_pred']!=part)]:
            chosen=[r for r in selected if fn(r)]
            summary[cat][label]={'points':len(chosen),**{k:median([r[k] for r in chosen]) for k in ('distance_to_other','normal_contrast_degrees','pca_fit_angle_degrees','neighbor_abs_dot')}}
        for name in ('all','lower_half','upper_half') if cat=='Bag' else ('all',):
            g=[r for r in objectgroups if r['category']==cat and r['group']==name]
            counts={key:sum(r[key] for r in g) for key in ('points','xyz_correct','normal_correct','fixed','new_wrong')}
            counts['xyz_recall']=counts['xyz_correct']/counts['points'];counts['normal_recall']=counts['normal_correct']/counts['points']
            counts['objects_gain_recall']=sum(r['normal_correct']>r['xyz_correct'] for r in g)
            summary[cat][name]=counts
    summary['motorbike33_confusion']={k:{'gt33':int(m[33].sum()),'correct33':int(m[33,33]),'false_positive33':int(m[:,33].sum()-m[33,33]),
        'gt33_wrong_destinations':{str(j):int(m[33,j]) for j in range(30,36) if j!=33},
        'false_positive_sources':{str(j):int(m[j,33]) for j in range(30,36) if j!=33}} for k,m in confusion.items()}
    for cat in ('Bag','Motorbike','Lamp'):
        summary.setdefault(cat,{})
        summary[cat]['normal_quality_by_outcome']={}
        for label in ('new_wrong','fixed','both_correct','both_wrong'):
            g=[r for r in quality if r['category']==cat and r['group']==label]
            summary[cat]['normal_quality_by_outcome'][label]={'objects':len(g),'object_median_pca_angle':median([r['pca_normal_angle_median_degrees'] for r in g]),'object_median_abs_dot':median([r['abs_neighbor_dot_median'] for r in g])}
    summary['lamp_regression_vs_others']={}
    for label,flag in [('large_regression',True),('other_lamps',False)]:
        g=[r for r in quality if r['category']=='Lamp' and r['group']=='all' and r['large_regression']==flag]
        summary['lamp_regression_vs_others'][label]={'objects':len(g),'object_median_pca_angle':median([r['pca_normal_angle_median_degrees'] for r in g]),'object_median_abs_dot':median([r['abs_neighbor_dot_median'] for r in g]),'object_median_signed_dot':median([r['signed_neighbor_dot_median'] for r in g])}
    for cat,part in [('Bag',4),('Motorbike',33)]:
        g=[r for r in pointrows if r['category']==cat]
        comparison={'contrast_comparable_objects':0,'fixed_contrast_greater_objects':0,
                    'distance_comparable_objects':0,'fixed_closer_than_both_correct_objects':0}
        for identity in {r['object_id'] for r in g}:
            own=[r for r in g if r['object_id']==identity]
            fixed=[r for r in own if r['xyz_pred']!=part and r['normal_pred']==part]
            wrong=[r for r in own if r['xyz_pred']!=part and r['normal_pred']!=part]
            correct=[r for r in own if r['xyz_pred']==part and r['normal_pred']==part]
            if fixed and wrong:
                comparison['contrast_comparable_objects']+=1
                comparison['fixed_contrast_greater_objects']+=int(median([r['normal_contrast_degrees'] for r in fixed])>median([r['normal_contrast_degrees'] for r in wrong]))
            if fixed and correct:
                comparison['distance_comparable_objects']+=1
                comparison['fixed_closer_than_both_correct_objects']+=int(median([r['distance_to_other'] for r in fixed])<median([r['distance_to_other'] for r in correct]))
        summary[cat]['within_object_comparison']=comparison
    lower=[r for r in pointrows if r['category']=='Bag' and r['below_body_top95'] and r['object_id']!='02773838/5161d9adede671d6edc32c5c9ec9f827']
    summary['Bag']['upright_below_body_top95']={'points':len(lower),'xyz_correct':sum(r['xyz_pred']==4 for r in lower),'normal_correct':sum(r['normal_pred']==4 for r in lower)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,name in zip(axes,('lower_half','upper_half')):
        s=summary['Bag'][name];ax.bar(['XYZ','XYZ+normals'],[s['xyz_recall'],s['normal_recall']]);ax.set(ylim=(0,1),ylabel='Recall on unique GT strap positions',title='Bag strap '+name)
    fig.savefig(out/'bag_paired_height.png',dpi=140);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
