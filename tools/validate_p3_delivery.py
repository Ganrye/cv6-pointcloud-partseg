"""Validate checked-in P3 tables, derived analyses and report links without weights."""
import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1];RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def near(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=1e-11),(a,b)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-log',type=Path,help='Optional log from a completed unittest run')
    args=parser.parse_args()
    checks=[]
    pairs=read(RESULTS/'paired_objects.csv');cats=read(RESULTS/'category_comparison.csv')
    parts=read(RESULTS/'category_part_comparison.csv')
    summary=json.loads((RESULTS/'comparison.json').read_text(encoding='utf-8'))
    assert len(pairs)==2874 and len({r['object_id'] for r in pairs})==2874
    assert len(cats)==16 and len(parts)==50
    objects={r['object_id']:r for r in pairs}
    for r in pairs:
        assert sum(int(r[k]) for k in ('wrong_to_right','right_to_wrong','both_right','both_wrong'))==int(r['points'])==2048
        near(r['xyz_accuracy'],(int(r['both_right'])+int(r['right_to_wrong']))/2048)
        near(r['normal_accuracy'],(int(r['both_right'])+int(r['wrong_to_right']))/2048)
        near(r['delta_iou_pp'],100*(float(r['normal_iou'])-float(r['xyz_iou'])))
    for model,prefix in [('XYZ','xyz'),('XYZ_normals','normal')]:
        ref=summary['evaluations'][model]
        near(ref['instance_miou'],np.mean([float(r[prefix+'_iou']) for r in pairs]))
        near(ref['accuracy'],np.mean([float(r[prefix+'_accuracy']) for r in pairs]))
        near(ref['class_miou'],np.mean([float(r[prefix+'_iou']) for r in cats]))
        for c in cats:
            own=[r for r in pairs if r['category']==c['category']]
            assert len(own)==int(c['objects'])
            near(c[prefix+'_iou'],np.mean([float(r[prefix+'_iou']) for r in own]))
        grouped=defaultdict(list)
        for r in read(RESULTS/model/'analysis/per_shape_parts.csv'):
            union=int(r['gt_points'])+int(r['pred_points'])-int(r['intersection'])
            assert union==int(r['union'])
            near(r['iou'],int(r['intersection'])/union if union else 1)
            grouped[r['object_id']].append(float(r['iou']))
        assert set(grouped)==set(objects)
        for identity,values in grouped.items():near(np.mean(values),objects[identity][prefix+'_iou'])
        matrix=np.load(RESULTS/model/'analysis/confusion_counts.npy')
        assert int(matrix.sum())==5885952
        near(np.trace(matrix)/matrix.sum(),ref['accuracy'])
    checks.append('2874 paired objects, 16 categories, 50 parts, individual IoUs and both global aggregations')
    for key in ('wrong_to_right','right_to_wrong','both_right','both_wrong'):
        assert sum(int(r[key]) for r in pairs)==summary[key]
    checks.append('four point-transition states and accuracy changes')
    small=read(RESULTS/'small_part_absorption/small_object_parts.csv')
    assert len(small)==681 and len({r['object_id'] for r in small})==547
    for key,total in [('gt_points',29822),('wrong_points',10748),('to_largest_points',7731),('to_any_larger_points',10327)]:
        assert sum(int(r[key]) for r in small)==total
    assert all(0<int(r['gt_points'])<=102 for r in small)
    assert sum(int(r['to_largest_points'])/int(r['gt_points'])>=.5 for r in small)==216
    table=read(RESULTS/'table49_audit/size_effect_per_object.csv')
    assert len(table)==316 and sum(int(r['pred_points'])==0 for r in table)==206
    low=[r for r in table if int(r['gt_points'])<=200]
    assert len(low)==193 and sum(int(r['pred_points'])==0 for r in low)==185
    targets=read(RESULTS/'normal_hypothesis_checks/unique_target_points.csv')
    for cat,part,n,fixed,lost in [('Bag',4,2106,426,13),('Motorbike',33,714,20,75)]:
        selected=[r for r in targets if r['category']==cat]
        assert len(selected)==n
        assert sum(int(r['xyz_pred'])!=part and int(r['normal_pred'])==part for r in selected)==fixed
        assert sum(int(r['xyz_pred'])==part and int(r['normal_pred'])!=part for r in selected)==lost
    checks.append('small-part census, Table49 omission, and normal-hypothesis paired counts')
    large=read(RESULTS/'normal_regressions/all_large_regressions.csv')
    drops=read(RESULTS/'normal_regressions/all_miou_drops_at_least_10pp.csv')
    assert len(large)==59 and len(drops)==96
    assert {r['object_id'] for r in drops}=={r['object_id'] for r in pairs if float(r['delta_iou_pp'])<=-10}
    assert all(int(r['right_to_wrong'])>=205 and int(r['right_to_wrong'])>int(r['wrong_to_right']) for r in large)
    html=(ROOT/'assets/p3_gallery.html').read_text(encoding='utf-8')
    assert 'value="drop10"' in html and 'value="large_error"' in html
    try:
        script=html.split('<script>',1)[1].split('</script>',1)[0]
        result=subprocess.run(['node','--check'],input=script,text=True,capture_output=True)
        assert result.returncode==0,result.stderr
        js_check='passed'
    except FileNotFoundError:
        js_check='not run: Node.js not installed'
    checks.append('59 widespread regressions, 96 mIoU drops and viewer filter options')
    files=[ROOT/'README.md',*ROOT.glob('docs/P3*.md'),ROOT/'docs/后续研究方向讨论.md',*RESULTS.rglob('*.md')]
    links=0
    for f in files:
        for dest in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',f.read_text(encoding='utf-8-sig')):
            dest=dest.strip().strip('<>')
            if re.match(r'^[a-zA-Z][\w+.-]*:',dest) or dest.startswith('#'):continue
            dest=dest.split('#',1)[0]
            if not dest:continue
            # This validation file is generated at the end of the successful check.
            target=(f.parent/dest).resolve()
            assert target.is_file() or target.is_dir() or target==RESULTS/'delivery_validation.json',(str(f),dest)
            links+=1
    checks.append(f'{len(files)} Markdown files and {links} local document/image links')
    predictions={}
    for k,v in summary['evaluations'].items():
        directory=Path(v['directory'])/'all_predictions'
        if (directory/'manifest.csv').exists():
            records=read(directory/'manifest.csv')
            assert len(records)==2874 and all((directory/r['file']).exists() for r in records)
            predictions[k]={'verified_local_npz':len(records),'included_in_git':False}
        else:predictions[k]={'status':'local prediction cache not available; checked-in tables verified','included_in_git':False}
    output={'date':'2026-11-01','passed':True,'checks':checks,'javascript_syntax':js_check,
        'validation_environment':{'python':platform.python_version(),'numpy':np.__version__},'local_predictions':predictions}
    if args.test_log:
        log=args.test_log.read_text(encoding='utf-8-sig')
        assert re.search(r'Ran 24 tests in',log) and re.search(r'^OK\s*$',log,re.M)
        assert 'skipped' not in log.lower()
        output['test_suite']={'tests':24,'passed':24,'skipped':0,
            'log_file':args.test_log.name,'log_sha256':hashlib.sha256(args.test_log.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'normalization':'CRLF-to-LF',
            'command':'python -m unittest discover -s tests -v','environment':'local CUDA-enabled Python; real GPU resume tests included'}
    else:
        existing=RESULTS/'delivery_validation.json'
        if existing.exists():output['previous_test_suite']=json.loads(existing.read_text(encoding='utf-8')).get('test_suite')
    (RESULTS/'delivery_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
