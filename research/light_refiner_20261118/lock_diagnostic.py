"""Lock final-epoch diagnostic snapshots before first audit/test inference."""
import json
import torch
from study_common import HERE,sha,write_json


def main():
    path=HERE/'locked_models.json'
    lock=json.loads(path.read_text())
    if (HERE/'evaluation_complete.json').exists():raise RuntimeError('Evaluation already completed; do not modify the lock')
    assert not (HERE/'feature_cache/test/manifest.json').exists(), 'Secondary snapshots must precede test export'
    entries=[]
    for v in ['A','B','C']:
        root=HERE/'models'/v
        last=torch.load(root/'last.pth',map_location='cpu',weights_only=False)
        assert last['epoch']==24 and last['protocol_sha256']==sha(HERE/'protocol.json')
        file=root/'final_epoch.pth'
        torch.save(dict(variant=v,epoch=24,state_dict=last['state_dict'],protocol_sha256=last['protocol_sha256'],
            interpretation='fixed final epoch, diagnostic only, not the guarded deployment choice'),file)
        entries.append(dict(variant=v+'_final',base_variant=v,checkpoint=str(file.relative_to(HERE)),sha256=sha(file),selected_epoch=24))
    lock.update(diagnostic_models=entries,diagnostic_addendum_sha256=sha(HERE/'diagnostic_addendum.json'))
    write_json(path,lock)
    print('Final-epoch diagnostic checkpoints locked before test export',flush=True)


if __name__=='__main__':main()
