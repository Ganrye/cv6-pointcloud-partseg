"""Aligned trace export/analysis for a future real run; no model training.

The exporter accepts arrays already produced by inference. GT is stored for
evaluation only and is never used to choose candidates or acceptance.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

PARTS={'Airplane':list(range(4)),'Bag':[4,5],'Cap':[6,7],'Car':list(range(8,12)),
       'Chair':list(range(12,16)),'Earphone':[16,17,18],'Guitar':[19,20,21],
       'Knife':[22,23],'Lamp':[24,25,26,27],'Laptop':[28,29],
       'Motorbike':list(range(30,36)),'Mug':[36,37],'Pistol':[38,39,40],
       'Rocket':[41,42,43],'Skateboard':[44,45,46],'Table':[47,48,49]}

def numpy(a):
    return a.detach().cpu().numpy() if hasattr(a,'detach') else np.asarray(a)

def export_object(path, *, points, truth, first_logp, center_idx, proposal_logp,
                  gate_logit, accepted_at_centers, final_logp, category):
    """Call with one object's actual outputs; accepts torch tensors or NumPy arrays.

    accepted_at_centers must be the EXISTING inference rule's decision. This
    helper neither changes the policy nor makes acceptance depend on GT.
    """
    allowed=np.array(PARTS[category]);first=numpy(first_logp);final=numpy(final_logp)
    indices=numpy(center_idx).astype(int);proposal_c=numpy(proposal_logp)
    assert first.ndim==2 and first.shape==final.shape and first.shape[1]==50
    n=len(first)
    assert indices.ndim==1 and len(set(indices.tolist()))==len(indices)
    assert np.all((indices>=0)&(indices<n)) and proposal_c.shape==(len(indices),50)
    selected=np.zeros(n,bool);selected[indices]=True
    accepted=np.zeros(n,bool);accepted[indices]=numpy(accepted_at_centers).astype(bool)
    first_label=allowed[np.argmax(first[:,allowed],axis=1)]
    proposal=first_label.copy();proposal[indices]=allowed[np.argmax(proposal_c[:,allowed],axis=1)]
    final_label=allowed[np.argmax(final[:,allowed],axis=1)]
    score=np.full(n,np.nan);score[indices]=numpy(gate_logit)
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,points=numpy(points),truth=numpy(truth).astype(int),
        first=first_label,proposal=proposal,selected=selected,accepted=accepted,final=final_label,
        gate_logit=score,first_global=np.argmax(first,axis=1),final_global=np.argmax(final,axis=1))

def iou(gt,pred,part):
    union=np.sum((gt==part)|(pred==part))
    return float(np.sum((gt==part)&(pred==part))/union) if union else 1.0

def analyze_file(path,category):
    with np.load(path,allow_pickle=False) as d:
        arrays={k:d[k] for k in ('points','truth','first','proposal','selected','accepted','final')}
    p,g,f,q,s,a,z=(arrays[k] for k in ('points','truth','first','proposal','selected','accepted','final'))
    n=len(g)
    if p.shape!=(n,3) or not np.isfinite(p).all():raise ValueError('Bad XYZ coordinates')
    if any(v.shape!=(n,) for v in (g,f,q,s,a,z)):raise ValueError('Unaligned point arrays')
    if s.dtype!=bool or a.dtype!=bool:raise ValueError('Masks must be boolean')
    if any(not np.issubdtype(v.dtype,np.integer) for v in (g,f,q,z)):raise ValueError('Labels must be integer')
    if any(not np.isin(v,PARTS[category]).all() for v in (g,f,q,z)):raise ValueError('Illegal category part')
    if np.any(a&~s) or np.any(q[~s]!=f[~s]):raise ValueError('Changed outside candidate region')
    if not np.array_equal(z,np.where(a,q,f)):raise ValueError('Final differs from accepted proposal merge')
    beneficial=s&(f!=g)&(q==g);harmful=s&(f==g)&(q!=g)
    wrong_again=s&(f!=g)&(q!=g);unchanged_right=s&(f==g)&(q==g)
    counts=Counter(points=n,selected=int(s.sum()),selected_wrong=int((s&(f!=g)).sum()),
        beneficial=int(beneficial.sum()),harmful=int(harmful.sum()),wrong_again=int(wrong_again.sum()),
        unchanged_right=int(unchanged_right.sum()),accepted=int(a.sum()),
        actual_changed=int((f!=z).sum()),accepted_no_label_change=int((a&(f==z)).sum()),
        beneficial_accepted=int((beneficial&a).sum()),beneficial_rejected=int((beneficial&~a).sum()),
        harmful_accepted=int((harmful&a).sum()),harmful_rejected=int((harmful&~a).sum()),
        final_wrong_to_right=int(((f!=g)&(z==g)).sum()),final_right_to_wrong=int(((f==g)&(z!=g)).sum()))
    assert counts['beneficial']+counts['harmful']+counts['wrong_again']+counts['unchanged_right']==counts['selected']
    rows=[]
    for part in PARTS[category]:
        mask=g==part;gt=int(mask.sum())
        if not gt:continue
        rows.append(dict(part=part,gt_points=gt,small=gt/n<=.05,
            candidate_coverage_of_gt_error=int((mask&s&(f!=g)).sum()),
            gt_error_before=int((mask&(f!=g)).sum()),
            beneficial_proposals=int((mask&beneficial).sum()),
            correct_before=int((mask&(f==g)).sum()),correct_after=int((mask&(z==g)).sum()),
            first_fp=int(((g!=part)&(f==part)).sum()),final_fp=int(((g!=part)&(z==part)).sum()),
            first_iou=iou(g,f,part),final_iou=iou(g,z,part),
            first_completely_unpredicted=not bool((f==part).any()),
            final_completely_unpredicted=not bool((z==part).any())))
    return counts,rows

def analyze_manifest(manifest_path,output):
    manifest_path=Path(manifest_path);meta=json.loads(manifest_path.read_text(encoding='utf-8'))
    required=('schema','split','checkpoint_sha256','sampling','objects')
    if any(k not in meta for k in required):raise ValueError('Missing run provenance')
    if meta['schema']!='refine-trace-v1' or meta['split'] not in ('val','test'):raise ValueError('Bad schema/split')
    total=Counter();objects=[];parts=[];ids=set();root=manifest_path.parent.resolve()
    for entry in meta['objects']:
        identity=entry['object_id']
        if identity in ids:raise ValueError('Duplicate object id')
        ids.add(identity);path=(root/entry['file']).resolve()
        if not path.is_relative_to(root):raise ValueError('Trace path escapes run directory')
        count,pr=analyze_file(path,entry['category']);total.update(count)
        objects.append(dict(object_id=identity,category=entry['category'],**count))
        parts.extend(dict(object_id=identity,category=entry['category'],**row) for row in pr)
    if not objects:raise ValueError('Empty run')
    dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('per_object.csv',objects),('per_object_part.csv',parts)]:
        with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(scope='aligned trace analysis; GT used only for evaluation',split=meta['split'],
        checkpoint_sha256=meta['checkpoint_sha256'],objects=len(objects),counts=dict(total),
        small_instances=sum(q['small'] for q in parts))
    (dest/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('manifest');parser.add_argument('--output',required=True)
    args=parser.parse_args();print(json.dumps(analyze_manifest(args.manifest,args.output),ensure_ascii=False))
