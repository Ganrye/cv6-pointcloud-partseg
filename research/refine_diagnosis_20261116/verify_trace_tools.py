"""Artificial four-state fixture, kept in a temporary directory, never research results."""
import json
from pathlib import Path
import tempfile
import numpy as np
from trace_tools import export_object, analyze_file, analyze_manifest

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);n=100
    g=np.full(n,5);g[:5]=4
    f=g.copy();f[0]=5;f[1]=5
    q=f.copy();q[0]=4;q[2]=5;q[5]=4
    selected=np.array([0,1,2,3,5]);a=np.array([True,False,True,True,False])
    z=f.copy();z[selected[a]]=q[selected[a]]
    def logp(labels):
        scores=np.full((len(labels),50),-20.);scores[np.arange(len(labels)),labels]=0
        return scores
    export_object(root/'object.npz',points=np.zeros((n,3)),truth=g,first_logp=logp(f),
        center_idx=selected,proposal_logp=logp(q[selected]),gate_logit=np.zeros(len(selected)),
        accepted_at_centers=a,final_logp=logp(z),category='Bag')
    c,parts=analyze_file(root/'object.npz','Bag')
    assert [c[k] for k in ('beneficial','harmful','wrong_again','unchanged_right')]==[1,2,1,1]
    assert c['accepted']==3 and c['actual_changed']==2 and c['accepted_no_label_change']==1
    assert c['beneficial_accepted']==1 and c['harmful_accepted']==1 and c['harmful_rejected']==1
    assert parts[0]['small'] and parts[0]['gt_points']==5 and parts[0]['first_fp']==0
    manifest=dict(schema='refine-trace-v1',split='val',checkpoint_sha256='synthetic-fixture-not-a-model',
                  sampling={'fixture':True},objects=[dict(object_id='synthetic',category='Bag',file='object.npz')])
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    result=analyze_manifest(root/'manifest.json',root/'analysis')
    assert result['objects']==1 and result['small_instances']==1
    with np.load(root/'object.npz') as saved:bad={k:saved[k] for k in saved.files}
    bad['final']=bad['first'];np.savez_compressed(root/'bad.npz',**bad)
    try:analyze_file(root/'bad.npz','Bag')
    except ValueError:pass
    else:raise AssertionError('Inconsistent final merge was not rejected')
print('PASS: four proposal states, gate accept/reject, no-op acceptance, small-part metrics, invalid merge rejection. Synthetic fixtures removed.')
