"""Posthoc GT-neighborhood diagnostic, never used by an acceptance policy."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
manifest=json.loads((HERE/'audit_traces/gain/manifest.json').read_text())
rows=[];totals={key:0 for key in ['first_wrong','fixed','harmed','first_wrong_mixed','fixed_mixed','harmed_mixed']}
for e in manifest['objects']:
    with np.load(HERE/'audit_traces/gain'/e['file']) as a:p,g,f,z=(a[k] for k in ['points','truth','first','final'])
    unique,ix,inv=np.unique(p,axis=0,return_index=True,return_inverse=True)
    gu=g[ix];assert np.array_equal(gu[inv],g)
    _,neighbors=cKDTree(unique).query(unique,k=min(16,len(unique)))
    mixed_unique=(gu[neighbors]!=gu[:,None]).any(-1)
    mixed=mixed_unique[inv]
    wrong=f!=g;fixed=wrong&(z==g);harm=(~wrong)&(z!=g)
    allowed=np.unique(np.r_[g,f,z]);whole_missing=any((g==part).any() and not(f==part).any() for part in allowed)
    new_absent=any(not(g==part).any() and not(f==part).any() and (z==part).any() for part in allowed)
    row=dict(object_id=e['object_id'],category=e['category'],first_wrong=int(wrong.sum()),fixed=int(fixed.sum()),harmed=int(harm.sum()),
        first_wrong_mixed=int((wrong&mixed).sum()),fixed_mixed=int((fixed&mixed).sum()),harmed_mixed=int((harm&mixed).sum()),
        fixed_mixed_fraction=float((fixed&mixed).sum()/fixed.sum()) if fixed.any() else None,
        harmed_mixed_fraction=float((harm&mixed).sum()/harm.sum()) if harm.any() else None,
        has_initial_whole_part_omission=whole_missing,new_absent_label=new_absent)
    rows.append(row)
    for key in totals:totals[key]+=row[key]
with (HERE/'audit_boundary_proxy.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
eligible=[r for r in rows if r['fixed']>=20 and r['fixed_mixed_fraction']>=.8 and not r['has_initial_whole_part_omission'] and not r['new_absent_label']]
best=max(eligible,key=lambda r:r['fixed']-r['harmed']) if eligible else None
summary=dict(scope='posthoc diagnostic only; not a true geometric boundary',
    definition='16 nearest unique XYZ input positions contain different GT parts; pooled counts retain original sampled point weights',
    totals=totals,first_wrong_mixed_fraction=totals['first_wrong_mixed']/totals['first_wrong'],
    fixed_mixed_fraction=totals['fixed_mixed']/totals['fixed'],harmed_mixed_fraction=totals['harmed_mixed']/totals['harmed'],
    case=best,limitations='GT-mixed neighborhoods may bridge separate surfaces or sparse regions; this is not proof of error cause')
(HERE/'audit_boundary_proxy.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
