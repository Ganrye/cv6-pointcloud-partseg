"""Independent post-run conservation, trace and provenance checks."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary=read('strategy_summary.csv');objects=read('per_object.csv');parts=read('per_object_part.csv')
for s in summary:
    rr=[r for r in objects if r['strategy']==s['strategy'] and r['partition']==s['partition']]
    pp=[p for p in parts if p['strategy']==s['strategy'] and p['partition']==s['partition']]
    assert len(rr)==int(s['objects'])
    assert abs(np.mean([float(r['instance_iou']) for r in rr])-float(s['instance_miou']))<1e-12
    assert sum(int(r['correct']) for r in rr)==int(s['correct'])
    assert sum(int(r['wrong_to_right'])-int(r['right_to_wrong']) for r in rr)==int(s['net_fixed'])
    small=[p for p in pp if p['small']=='True']
    assert len(small)==int(s['small_instances'])
    assert abs(np.mean([float(p['iou']) for p in small])-float(s['small_mean_iou']))<1e-12
for kind in ('error','gain'):
    trace=json.loads((HERE/'trace_audit'/kind/'summary.json').read_text())
    s=next(r for r in summary if r['partition']=='audit' and r['strategy']==kind+'_gate_tuned')
    for a,b in [('actual_changed','changed'),('final_wrong_to_right','wrong_to_right'),('final_right_to_wrong','right_to_wrong'),('beneficial','beneficial_proposals'),('harmful','harmful_proposals')]:
        assert trace['counts'][a]==int(s[b])
    assert trace['small_instances']==int(s['small_instances'])
manifest=json.loads((HERE/'cache/manifest.json').read_text())
assert manifest['protocol_sha256']==hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()
assert manifest['export_script_sha256']==hashlib.sha256((HERE/'export_validation.py').read_bytes()).hexdigest()
for source in manifest['sources']:
    assert source['sha256']==hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()
pilot=json.loads((HERE/'pilot_cache/manifest.json').read_text())
for e in pilot['objects']:
    with np.load(HERE/'pilot_cache'/e['file']) as a,np.load(HERE/'cache'/e['file']) as b:
        for k in a.files:assert np.allclose(a[k],b[k],rtol=1e-5,atol=1e-6)
result=dict(all_passed=True,summary_rows=len(summary),cross_checked_object_rows=len(objects),
    cross_checked_part_rows=len(parts),independent_trace_runs=2,repeat_inference_objects=len(pilot['objects']),
    checkpoint_hashes_unchanged=True,protocol_unchanged=True,backbone_training=False)
(HERE/'post_run_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result))
