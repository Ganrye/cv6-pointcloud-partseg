"""Evaluate frozen chosen head checkpoints; never reselect or fit on audit/test."""
import json
from pathlib import Path
import numpy as np
import torch
from study_common import HERE,Cache,seed,sha,write_json,write_csv
from refiner_models import Refiner
from train_refiners import evaluate


def main():
    seed()
    lock=json.loads((HERE/'locked_models.json').read_text())
    assert lock['locked_before_test'] and lock['protocol_sha256']==sha(HERE/'protocol.json')
    locked=lock['models']+lock.get('diagnostic_models',[])
    assert all(sha(HERE/e['checkpoint'])==e['sha256'] for e in locked)
    val,test=Cache('val'),Cache('test')
    audit_ids=np.array([i for i,e in enumerate(val.entries) if e['partition']=='audit'])
    assert len(audit_ids)==368 and len(test)==2874
    train=Cache('train')
    groups=[{e['object_id'] for e in c.entries} for c in [train,val,test]]
    assert all(not groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)])
    summaries=[];objects=[];parts=[]
    for split,cache,ids in [('audit',val,audit_ids),('test',test,np.arange(len(test)))]:
        metrics,rows=evaluate(None,cache,ids,'keep',policies=('keep',))
        summaries.append(dict(split=split,variant='XYZ',policy='keep',selected_epoch=0,parameters=0,**metrics['keep']))
        for obj,prs in rows['keep']:
            objects.append(dict(split=split,variant='XYZ',policy='keep',**obj))
            parts.extend(dict(split=split,variant='XYZ',policy='keep',**p) for p in prs)
        for info in locked:
            v=info['variant'];ck=torch.load(HERE/info['checkpoint'],map_location='cpu',weights_only=False)
            base=info.get('base_variant',v)
            assert ck['variant']==base and ck['protocol_sha256']==sha(HERE/'protocol.json')
            model=Refiner(base).cuda().eval();model.load_state_dict(ck['state_dict'],strict=True)
            traces=HERE/'traces'/split/v
            metrics,rows=evaluate(model,cache,ids,base,policies=('raw','confidence','oracle'),traces=traces)
            for policy,r in metrics.items():
                summaries.append(dict(split=split,variant=v,policy=policy,selected_epoch=info['selected_epoch'],parameters=sum(p.numel() for p in model.parameters()),**r))
                for obj,prs in rows[policy]:
                    objects.append(dict(split=split,variant=v,policy=policy,**obj))
                    parts.extend(dict(split=split,variant=v,policy=policy,**p) for p in prs)
            print(f'{split} {v}: '+json.dumps(metrics['raw']),flush=True)
    write_csv(HERE/'evaluation_summary.csv',summaries)
    write_csv(HERE/'evaluation_per_object.csv',objects)
    write_csv(HERE/'evaluation_per_object_part.csv',parts)
    cp=[]
    for split in ['audit','test']:
        for v,p in [('XYZ','keep')]+[(v['variant'],p) for v in locked for p in ['raw','confidence','oracle']]:
            selected=[x for x in parts if x['split']==split and x['variant']==v and x['policy']==p]
            for cat,part in sorted({(x['category'],x['part']) for x in selected}):
                ps=[x for x in selected if x['category']==cat and x['part']==part]
                small=[x for x in ps if x['small']]
                cp.append(dict(split=split,variant=v,policy=p,category=cat,part=part,objects=len(ps),
                    gt_present_instances=sum(x['gt']>0 for x in ps),small_instances=len(small),
                    all_mean_iou=float(np.mean([x['iou'] for x in ps])),
                    present_mean_iou=float(np.mean([x['iou'] for x in ps if x['gt']>0])) if any(x['gt']>0 for x in ps) else None,
                    small_mean_iou=float(np.mean([x['iou'] for x in small])) if small else None,
                    small_gt_points=sum(x['gt'] for x in small),small_tp=sum(x['tp'] for x in small),small_fp=sum(x['fp'] for x in small),
                    small_recovered=sum(x['recovered'] for x in small),small_harm=sum(x['harm'] for x in small),
                    new_absent=sum(x['new_absent'] for x in ps)))
    write_csv(HERE/'evaluation_category_part.csv',cp)
    write_json(HERE/'evaluation_complete.json',dict(complete=True,head_selection_locked=True,protocol_sha256=sha(HERE/'protocol.json'),
        locked_models_sha256=sha(HERE/'locked_models.json'),source_backbone_unchanged=sha(Path(json.loads((HERE/'protocol.json').read_text())['backbone']))==json.loads((HERE/'protocol.json').read_text())['backbone_sha256'],
        split_ids_disjoint=True,summary_rows=len(summaries),object_rows=len(objects),part_rows=len(parts),
        selected_variant=lock['selected_variant'],fit_on_audit=False,fit_on_test=False))


if __name__=='__main__':main()
