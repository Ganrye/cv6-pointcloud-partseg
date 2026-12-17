"""Reproduce final-model case metrics and figures from the published paired exports.

No JavaScript execution, model training, checkpoint deserialization or label edits.
Run from the repository root:
  python tools/p4_final_cases.py --raw-root data/shapenetcore_partanno_segmentation_benchmark_v0_normal
"""
from pathlib import Path
import argparse,base64,csv,hashlib,json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from mpl_toolkits.mplot3d import proj3d

PACKAGE=Path(__file__).resolve().parents[1]/'results/p4_final_20261216'
RAW_ROOT=Path(__file__).resolve().parents[1]/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
SOURCE_SHA256='e951c856be5ce62444dda36ef26f6337e934bcfb8a91bd35dae253e15444769a'
SELECTION=[
 {'tag':'F01_Lamp_gain','category':'Lamp','id':'03636649/f7a4590c54e2ac7ce62fad6b4f42c880','role':'clear_improvement','focus_part':26,'reason':'Published XYZ gain example: recovery of a truly present 51-point part, with no newly harmed point.'},
 {'tag':'F02_Bag_harm','category':'Bag','id':'02773838/4e4fcfffec161ecaed13f430b2941481','role':'remaining_harm','focus_part':4,'reason':'Published XYZ decline example: actual baseline-correct/final-wrong points and increased Part 4 false positives; both GT parts are present.'},
]
PALETTE=['#2563eb','#f97316','#16a34a','#a855f7','#e11d48','#06b6d4']

def parse_source(path):
    content=path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=SOURCE_SHA256:raise ValueError('Source bytes differ from the audited GitHub export')
    text=content.decode('utf-8');start=text.index('{')
    data,end=json.JSONDecoder().raw_decode(text[start:])
    if text[start+end:].strip()!=';':raise ValueError('Unexpected JavaScript suffix')
    if data['total']!=2874:raise ValueError('Unexpected test population')
    return data

def decode(item,parts):
    raw=base64.b64decode(item['data'],validate=True)
    if len(raw)!=2048*11:raise ValueError('Expected one complete 2048-point paired export')
    packed=np.frombuffer(raw,dtype='<i2',count=2048*3).reshape(2048,3).copy()
    points=packed.astype(np.float32)/32767.0
    labels=np.frombuffer(raw,dtype=np.uint8,offset=2048*6).reshape(5,2048).copy()
    if not all(np.isin(row,parts).all() for row in labels):raise ValueError('Illegal part label')
    return points,labels,hashlib.sha256(raw).hexdigest()

def recover_raw(raw_root,object_id,packed_points,truth):
    path=raw_root/(object_id+'.txt')
    raw=np.loadtxt(path,dtype=np.float32)
    xyz=raw[:,:3].copy();xyz=xyz-np.mean(xyz,axis=0)
    xyz=xyz/np.max(np.sqrt(np.sum(xyz**2,axis=1)))
    key=f'sha256-mt19937-choice-replacement-v1|42|{object_id}'
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little')
    indices=np.random.RandomState(seed).choice(len(raw),2048,replace=True)
    gt=raw[indices,-1].astype(np.uint8)
    if not np.array_equal(gt,truth):raise ValueError('Raw GT does not exactly match the published sampling order')
    points=xyz[indices]
    error=float(np.abs(points-packed_points).max())
    if error>1.1/32767:raise ValueError(f'Coordinate mismatch exceeds quantization allowance: {error}')
    members=json.loads((raw_root/'train_test_split/shuffled_test_file_list.json').read_text(encoding='utf-8'))
    if object_id not in {'/'.join(x.replace('\\','/').split('/')[-2:]) for x in members}:raise ValueError('Object is not in the test list')
    return points,indices,{'mode':'restored_float32_from_verified_raw_sampling','raw_file':object_id+'.txt','raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'gt_exact':True,'max_abs_packed_coordinate_error':error,'quantization_allowance':1.1/32767,'sampling_seed':42,'sampling_method':'sha256-mt19937-choice-replacement-v1'}

def metrics(truth,prediction,parts):
    rows=[]
    for part in parts:
        gt=truth==part;pred=prediction==part
        tp=int((gt&pred).sum());union=int((gt|pred).sum())
        rows.append({'part':int(part),'gt_points':int(gt.sum()),'predicted_points':int(pred.sum()),'tp':tp,'fp':int((pred&~gt).sum()),'fn':int((gt&~pred).sum()),'intersection':tp,'union':union,'iou':tp/union if union else 1.0})
    return {'shape_iou':float(np.mean([r['iou'] for r in rows])),'accuracy':float((truth==prediction).mean()),'errors':int((truth!=prediction).sum()),'parts':rows}

def projection(points):
    center=(points.min(0)+points.max(0))/2
    radius=max(float(np.ptp(points,axis=0).max())/2,0.01)*1.08
    fig=plt.figure();ax=fig.add_subplot(projection='3d');ax.set_proj_type('ortho')
    ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
    ax.set_box_aspect((1,1,1));ax.view_init(elev=20,azim=-60,vertical_axis='y')
    x,y,z=proj3d.proj_transform(*points.T,ax.get_proj());plt.close(fig)
    return x,y,np.argsort(z,kind='stable')[::-1]

def bounds(x,y,pad=0.065):
    margin=max(float(np.ptp(x)),float(np.ptp(y)),1e-5)*pad
    return (float(x.min()-margin),float(x.max()+margin),float(y.min()-margin),float(y.max()+margin))

def draw(ax,x,y,order,colors,limits,size=5,rectangle=None):
    ax.scatter(x[order],y[order],c=np.asarray(colors)[order],s=size,edgecolors='none')
    ax.set(xlim=limits[:2],ylim=limits[2:]);ax.set_aspect('equal');ax.set_axis_off()
    if rectangle:
        x0,x1,y0,y1=rectangle
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#1D6CB2',linewidth=1.2,linestyle='--'))

def write_csv(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=PACKAGE/'source/demo_samples.js');parser.add_argument('--output',type=Path,default=PACKAGE);parser.add_argument('--raw-root',type=Path,default=RAW_ROOT)
    args=parser.parse_args();out=args.output
    required=[args.raw_root/'train_test_split/shuffled_test_file_list.json']+[args.raw_root/(spec['id']+'.txt') for spec in SELECTION]
    missing=[str(path) for path in required if not path.is_file()]
    if missing:parser.error('Required original data is missing. Set --raw-root to the ShapeNetPart directory. No output was changed. Missing: '+', '.join(missing))
    dataset=parse_source(args.source)
    for folder in ('figures','data','provenance'):(out/folder).mkdir(parents=True,exist_ok=True)
    records=[];flat=[];per_parts=[]
    for spec in SELECTION:
        group=dataset['categories'][spec['category']]
        item=next(v for v in group['cases'] if v['id']==spec['id'])
        packed,sets,packed_hash=decode(item,group['parts'])
        gt,baseline,final=sets[0],sets[1],sets[2]
        points,indices,coordinate_source=recover_raw(args.raw_root,spec['id'],packed,gt)
        old,new=metrics(gt,baseline,group['parts']),metrics(gt,final,group['parts'])
        corrected=(baseline!=gt)&(final==gt);harmed=(baseline==gt)&(final!=gt)
        both_right=(baseline==gt)&(final==gt);both_wrong=(baseline!=gt)&(final!=gt)
        assert int(corrected.sum()+harmed.sum()+both_right.sum()+both_wrong.sum())==2048
        assert old['errors']-new['errors']==int(corrected.sum()-harmed.sum())
        focus=gt==spec['focus_part'] if spec['role']=='clear_improvement' else harmed
        x,y,order=projection(points);whole=bounds(x,y,0.10);roi=list(bounds(x[focus],y[focus],0.30))
        # Keep the diagnostic ROI inside the full-object view, without moving points.
        roi=[max(roi[0],whole[0]),min(roi[1],whole[1]),max(roi[2],whole[2]),min(roi[3],whole[3])]
        palette=dict(zip(group['parts'],PALETTE));colormaps=[[palette[int(v)] for v in labels] for labels in (gt,baseline,final)]
        # Select the identical projected ROI in all columns, then pad its bounds.
        mask=(x>=roi[0])&(x<=roi[1])&(y>=roi[2])&(y<=roi[3])
        local_order=order[mask[order]]
        if not len(local_order):raise ValueError('Empty diagnostic ROI')
        zoom=bounds(x[mask],y[mask],0.12)
        fig,axes=plt.subplots(2,3,figsize=(15,7),dpi=220,gridspec_kw={'height_ratios':[2,1]})
        for col,(heading,colors) in enumerate(zip(('GT','PointNet initial','Local refiner + MLP final'),colormaps)):
            draw(axes[0,col],x,y,order,colors,whole,4,roi);axes[0,col].set_title(heading,fontsize=15)
            draw(axes[1,col],x,y,local_order,colors,zoom,13);axes[1,col].set_title('Same region enlarged',fontsize=12)
        fig.suptitle(f"{spec['category']} | XYZ | Shape IoU {old['shape_iou']:.2%} to {new['shape_iou']:.2%} | Corrected {int(corrected.sum())}, newly harmed {int(harmed.sum())}",fontsize=16)
        fig.tight_layout(rect=(0,0.025,1,0.95));combined=out/'figures'/f"{spec['tag']}_comparison.png"
        fig.savefig(combined,dpi=220,facecolor='white');plt.close(fig)
        change_colors=np.full(2048,'#CBD5E1',dtype='<U7');change_colors[corrected]='#16A34A';change_colors[harmed]='#DC2626'
        fig,ax=plt.subplots(figsize=(6,4),dpi=220)
        draw(ax,x,y,order,change_colors,whole,7)
        ax.scatter(x[corrected],y[corrected],c='#16A34A',s=15,edgecolors='none')
        ax.scatter(x[harmed],y[harmed],c='#DC2626',s=15,edgecolors='none')
        ax.set_title(f"Corrected {int(corrected.sum())} (green), newly harmed {int(harmed.sum())} (red)",fontsize=12)
        change_path=out/'figures'/f"{spec['tag']}_changes.png";fig.savefig(change_path,dpi=220,facecolor='white',bbox_inches='tight');plt.close(fig)
        np.savez_compressed(out/'data'/f"{spec['tag']}.npz",points=points,packed_points=packed,truth=gt,baseline=baseline,final=final,baseline_normals=sets[3],final_normals=sets[4],sample_indices=indices,corrected=corrected,harmed=harmed,object_id=np.array(spec['id']))
        row={'case':spec['tag'],'role':spec['role'],'category':spec['category'],'object_id':spec['id'],'route':'XYZ','points':2048,'baseline_iou':old['shape_iou'],'final_iou':new['shape_iou'],'delta_iou_pp':100*(new['shape_iou']-old['shape_iou']),'baseline_accuracy':old['accuracy'],'final_accuracy':new['accuracy'],'baseline_errors':old['errors'],'final_errors':new['errors'],'corrected':int(corrected.sum()),'newly_harmed':int(harmed.sum()),'both_right':int(both_right.sum()),'both_wrong':int(both_wrong.sum())}
        flat.append(row)
        for before,after in zip(old['parts'],new['parts']):
            per_parts.append({'case':spec['tag'],'part':before['part'],'gt_points':before['gt_points'],'baseline_tp':before['tp'],'final_tp':after['tp'],'baseline_fp':before['fp'],'final_fp':after['fp'],'baseline_fn':before['fn'],'final_fn':after['fn'],'baseline_iou':before['iou'],'final_iou':after['iou']})
        records.append({**row,'selection_reason':spec['reason'],'published_role':['largest_gain','middle_change','largest_drop'][group['cases'].index(item)],'focus_part':spec['focus_part'],'coordinate_source':coordinate_source,'packed_bytes_sha256':packed_hash,'parts_before':old['parts'],'parts_final':new['parts'],'view':{'projection':'orthographic','elevation':20,'azimuth':-60,'vertical_axis':'y','roi_projected':roi,'zoom_display_bounds':list(zoom),'zoom_points':int(mask.sum()),'full_padding_fraction':0.10,'zoom_padding_fraction':0.12,'roi_selection':'GT focus part' if spec['role']=='clear_improvement' else 'actual baseline-correct/final-wrong points'},'comparison_png':combined.relative_to(out).as_posix(),'changes_png':change_path.relative_to(out).as_posix()})
    write_csv(out/'case_metrics.csv',flat);write_csv(out/'part_metrics.csv',per_parts)
    result={'source_commit':'ccecb744aea23c334a8d7ab7bddacfc0e00c3d8b','source_git_blob':'a1a6a6ca7dfe19269dcf247a4dbcf237813d21b1','source_sha256':SOURCE_SHA256,'route':'XYZ','source_published_cases':48,'selection_scope':'Post-hoc selection from the 48 published demonstration cases, not a new random sample or a new full-test evaluation.','contribution':'Visualization, pointwise statistics and verification based on teammates final predictions; no final-model inference or training performed on this PC.','published_test_total':dataset['total'],'published_metrics':dataset['metrics'],'cases':records}
    (out/'provenance/case_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','cases':flat,'output':str(out.resolve())},ensure_ascii=False))

if __name__=='__main__':main()
