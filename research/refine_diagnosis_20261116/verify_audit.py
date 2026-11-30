"""Small counterexamples using the surviving source, not experimental model results."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path('F:/cv lab')
sys.path.insert(0,str(HERE))
from reproduce import parse_changes

source=(ROOT/'xhb/train_partseg_unc.py').read_text(encoding='utf-8-sig')
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='refine_gate_bce')
namespace={'torch':torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(ROOT/'xhb/train_partseg_unc.py'),'exec'),namespace)
loss=namespace['refine_gate_bce']
high=loss(torch.tensor([[3.0]]),torch.tensor([[True]])).item()
low=loss(torch.tensor([[-3.0]]),torch.tensor([[True]])).item()
assert high<low  # the supervision contains no candidate prediction at all

spec=importlib.util.spec_from_file_location('surviving_refine_head',ROOT/'xhb/refine_head.py')
head=importlib.util.module_from_spec(spec);spec.loader.exec_module(head)
idx=torch.tensor([[0]])
def lp(old,proposal):
    return torch.log_softmax(torch.tensor(old,dtype=torch.float32).reshape(1,1,-1),-1),torch.log_softmax(torch.tensor(proposal,dtype=torch.float32).reshape(1,1,-1),-1)
first,proposal=lp([3,0,-2],[0,-2,6])
final,accepted=head.hard_apply_refine(first,idx,proposal,torch.tensor([[3.0]]))
assert accepted.item() and first.argmax(-1).item()==0 and final.argmax(-1).item()==2
gt=1
assert first.argmax(-1).item()!=gt and final.argmax(-1).item()!=gt

a=[-8.0]*50;b=a.copy();a[10]=5;a[0]=4;b[11]=8;b[0]=5
first,proposal=lp(a,b)
final,accepted=head.hard_apply_refine(first,idx,proposal,torch.tensor([[3.0]]))
allowed=[0,1,2]
assert accepted.item()
assert first.argmax(-1).item()!=final.argmax(-1).item()
assert first[...,allowed].argmax(-1).item()==final[...,allowed].argmax(-1).item()==0

log=(ROOT/'viz_msg_baseline/analyze_refine_changes.out').read_text(encoding='utf-8-sig')
parse_changes(log)
try:
    parse_changes(log.replace('wrong->right: 31692','wrong->right: 31693',1))
except AssertionError:
    rejects_corruption=True
else:
    raise AssertionError('Altered log count was not rejected')
result=dict(scope='synthetic source-behavior checks, not real model inference',
    gate_bce_encourages_high_score_for_first_wrong_regardless_of_proposal=True,
    accepted_wrong_to_wrong_counterexample=True,
    accepted_but_same_legal_label_counterexample=True,
    altered_count_rejected=rejects_corruption,
    source_tests_passed=True)
(HERE/'源码反例核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result))
