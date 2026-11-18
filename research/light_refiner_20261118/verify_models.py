"""Meaningful pre-training checks: identity, GT independence, legal masks, gradients."""
import json
import time
import numpy as np
import torch
from study_common import HERE,Cache,batch,seed,write_json
from refiner_models import Refiner,forward_batch,loss_for_logits
from train_refiners import evaluate


def main():
    seed()
    cache=Cache('val',root=HERE/'pilot_cache')
    baseline,_=evaluate(None,cache,np.arange(4),'keep',policies=('keep',))
    assert baseline['keep']['wrong_to_right']==baseline['keep']['right_to_wrong']==baseline['keep']['changed']==0
    results=[]
    for variant in ['A','B','C']:
        model=Refiner(variant).cuda()
        data=batch(cache,[0,1,2,3],variant)
        output=forward_batch(model,data)
        assert torch.equal(output.argmax(-1),data['first'])
        assert not (output.argmax(-1)==49).any() # Pilot objects are Airplanes.
        original=data['truth'].clone();data['truth']=torch.zeros_like(original)
        assert torch.equal(output,forward_batch(model,data))
        data['truth']=original
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        losses=[]
        for step in range(5):
            optimizer.zero_grad();out=forward_batch(model,data);loss=loss_for_logits(out,data)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();losses.append(float(loss.detach()))
        assert losses[-1]<losses[0]
        if variant in ['B','C']:
            assert sum(float(p.grad.abs().sum()) for p in model.geometry.parameters() if p.grad is not None)>0
        if variant=='C':
            assert model.part_embedding.weight.grad is not None and model.part_embedding.weight.grad.abs().sum()>0
            assert data['context'].shape[1]==2048
        results.append(dict(variant=variant,parameters=sum(p.numel() for p in model.parameters()),
            identity_at_initialization=True,GT_not_forward_input=True,illegal_classes_masked=True,
            first_loss=losses[0],fifth_loss=losses[-1],finite_gradients=True))
    write_json(HERE/'model_checks.json',dict(all_passed=True,checks=results))
    print(json.dumps(results),flush=True)


if __name__=='__main__':main()
