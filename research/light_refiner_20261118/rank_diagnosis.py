"""Describe GT rank in existing frozen legal-part probability distributions."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'fixed_proposal_20261116'/'cache'


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    meta=json.loads((SOURCE/'manifest.json').read_text())
    partrows=[]
    accum=defaultdict(lambda:defaultdict(float))
    for e in meta['objects']:
        with np.load(SOURCE/e['file']) as d:
            g,f,allowed=d['truth'],d['first'],d['allowed']
            selected=np.zeros(len(g),bool);selected[d['candidate_idx']]=True
            counts={int(p):int((g==p).sum()) for p in allowed}
            for model,key in [('XYZ','first_prob'),('normals','proposal_prob')]:
                prob=d[key].astype(float)
                assert prob.shape==(2048,len(allowed))
                order=np.argsort(-prob,axis=1,kind='stable')
                gtlocal=np.searchsorted(allowed,g)
                assert np.array_equal(allowed[gtlocal],g)
                rank=(order==gtlocal[:,None]).argmax(-1)+1
                pgt=prob[np.arange(len(g)),gtlocal]
                pmax=prob.max(-1)
                for part in allowed:
                    mask=(g==part)&(f!=g)
                    if not mask.any():continue
                    n=counts[int(part)];small=0<n/len(g)<=.05
                    for region,regmask in [('all',np.ones(len(g),bool)),('selected',selected),('outside',~selected)]:
                        m=mask&regmask
                        row=dict(object_id=e['object_id'],category=e['category'],partition=e['partition'],model=model,
                            part=int(part),legal_part_count=len(allowed),gt_points=n,small=small,region=region,
                            first_wrong_points=int(m.sum()),rank1=int(((rank==1)&m).sum()),rank2=int(((rank==2)&m).sum()),
                            rank3=int(((rank==3)&m).sum()),rank4plus=int(((rank>=4)&m).sum()),
                            sum_gt_probability=float(pgt[m].sum()),sum_top1_gt_gap=float((pmax[m]-pgt[m]).sum()),
                            gt_prob_at_least_point1=int(((pgt>=.1)&m).sum()),gt_prob_under_point01=int(((pgt<.01)&m).sum()))
                        partrows.append(row)
                        for scope in ['all',e['partition']]:
                            for stratum in ['all_errors']+(['small_errors'] if small else []):
                                for group in [('category',e['category']),('legal_part_count',str(len(allowed))),('overall','all')]:
                                    a=accum[scope,model,stratum,region,*group]
                                    for k in ['first_wrong_points','rank1','rank2','rank3','rank4plus','sum_gt_probability','sum_top1_gt_gap','gt_prob_at_least_point1','gt_prob_under_point01']:
                                        a[k]+=row[k]
    rows=[]
    for key,a in sorted(accum.items()):
        scope,model,stratum,region,group_type,group=key
        n=int(a['first_wrong_points'])
        row=dict(scope=scope,model=model,stratum=stratum,region=region,group_type=group_type,group=group,
            **{k:int(v) if not k.startswith('sum_') else v for k,v in a.items()})
        row.update(top1_fraction=a['rank1']/n if n else None,top2_fraction=(a['rank1']+a['rank2'])/n if n else None,
            top3_fraction=(a['rank1']+a['rank2']+a['rank3'])/n if n else None,
            mean_gt_probability=a['sum_gt_probability']/n if n else None,
            mean_top1_gt_gap=a['sum_top1_gt_gap']/n if n else None,
            top2_tautological=group_type=='legal_part_count' and int(group)<=2,
            top3_tautological=group_type=='legal_part_count' and int(group)<=3)
        assert n==sum(int(a[k]) for k in ['rank1','rank2','rank3','rank4plus'])
        rows.append(row)
    write_csv(HERE/'rank_per_object_part.csv',partrows)
    write_csv(HERE/'rank_summary.csv',rows)
    audit=[r for r in rows if r['scope']=='audit' and r['stratum']=='small_errors' and r['region']=='all' and r['group_type']=='overall']
    (HERE/'rank_checks.json').write_text(json.dumps(dict(all_passed=True,objects=len(meta['objects']),
        notes='rank is descriptive only, GT never used as an inference input; finite legal-label spaces make some top-k results tautological',
        audit_small_errors=audit),indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
