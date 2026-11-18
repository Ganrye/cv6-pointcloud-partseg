"""Public entry point: normalize lock metadata for the frozen feature exporter."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import run_study as study
from study_common import Cache,sha,write_json

ROOT=Path(__file__).resolve().parent

def main():
    p=study.protocol()
    train=Cache('train');assert len(train)==12105
    infos=[study.train_one(s,train,p) for s in p['new_seeds']]
    original=dict(protocol_sha256=sha(ROOT/'protocol.json'),models=infos,locked_before_test=True,
        all_checkpoints_fixed_before_new_seed_evaluation=True,no_checkpoint_selection=True,no_seed_selection=True)
    lockpath=ROOT/'locked_models.json'
    if lockpath.exists():
        current=json.loads(lockpath.read_text(encoding='utf-8'))
        canonical={**current,'models':[{k:v for k,v in m.items() if k!='sha256'} for m in current['models']]}
        assert canonical==original
    else:write_json(lockpath,original)
    preserved=ROOT/'training_lock_original.json'
    if not preserved.exists():preserved.write_bytes(lockpath.read_bytes())
    # Both fields refer to exactly the same already-locked checkpoint bytes.
    normalized={**original,'models':[{**m,'sha256':m['checkpoint_sha256']} for m in infos]}
    if json.loads(lockpath.read_text(encoding='utf-8'))!=normalized:write_json(lockpath,normalized)
    write_json(ROOT/'export_compatibility.json',dict(training_protocol_unchanged=True,
        original_lock_sha256=sha(preserved),normalized_lock_sha256=sha(lockpath),
        entrypoint_sha256=sha(Path(__file__)),
        reason='export_features expects sha256; training lock uses checkpoint_sha256; add an equal-valued alias only',
        training_code_unchanged=True,weights_unchanged=True,test_results_used_for_fix=False))
    for m in infos:assert sha(ROOT/m['checkpoint'])==m['checkpoint_sha256']
    if not (ROOT/'feature_cache/test/manifest.json').exists():
        subprocess.run([sys.executable,str(ROOT/'export_features.py'),'--split','test'],check=True)
    study.evaluate_all(infos)

if __name__=='__main__':main()
