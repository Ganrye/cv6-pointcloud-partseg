"""Verify the normal-backed B pipeline before the full training run."""
import numpy as np
import torch
from study_common import HERE,Cache,batch,seed,write_json
from refiner_models import Refiner,forward_batch,loss_for_logits

seed(42)
cache=Cache('val',root=HERE/'pilot_cache')
model=Refiner('B').cuda()
assert sum(p.numel() for p in model.parameters())==25490
data=batch(cache,np.arange(4),'B')
logits=forward_batch(model,data)
assert torch.equal(logits.argmax(-1),data['first'])
gt=data['truth'].clone();small=data['small_gt'].clone()
data['truth']=torch.zeros_like(gt);data['small_gt']=~small
assert torch.equal(logits,forward_batch(model,data))
data['truth']=gt;data['small_gt']=small
assert data['geometry'].shape==(4,409,32,7)
optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
losses=[]
for step in range(5):
    optimizer.zero_grad();output=forward_batch(model,data)
    assert torch.all(data['legal50'].gather(2,output.argmax(-1)[...,None]))
    loss=loss_for_logits(output,data);assert torch.isfinite(loss)
    loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
assert losses[-1]<losses[0]
assert sum(float(p.grad.abs().sum()) for p in model.geometry.parameters() if p.grad is not None)>0
write_json(HERE/'model_checks.json',dict(all_passed=True,variant='B',parameters=25490,
    identity_initialization=True,GT_not_forward_input=True,legal_masks=True,finite_gradients=True,
    local_geometry_gradients=True,losses=losses))
print('normal-backed B pipeline checks passed',flush=True)
