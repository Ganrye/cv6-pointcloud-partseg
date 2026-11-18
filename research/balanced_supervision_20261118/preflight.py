"""Numerical Dice reference, train-only gradients, and cache reconstruction checks."""
import json
import numpy as np
import torch
from study import ROOT,SOURCE,Cache,Classifier,data_batch,losses,dice_loss,legal_prob,seed,write_json,sha

seed(42)
allowed=torch.tensor([[0,1,2,-1,-1,-1]],device='cuda')
truth=torch.tensor([[0,0,0,0,1]],device='cuda')
logits=torch.zeros(1,5,50,device='cuda',requires_grad=True)
logits.data[0,:,0]=torch.tensor([3.,2.,2.,1.,2.],device='cuda')
logits.data[0,:,1]=torch.tensor([0.,0.,1.,0.,1.],device='cuda')
d=dice_loss(logits,truth,allowed)
x=logits.detach().cpu().numpy()[0,:,:3];x=np.exp(x-x.max(-1,keepdims=True));q=x/x.sum(-1,keepdims=True)
reference=np.mean([1-(2*q[truth[0].cpu().numpy()==part,part].sum()+1e-6)/(q[:,part].sum()+int((truth==part).sum())+1e-6) for part in [0,1]])
assert abs(float(d.detach())-reference)<1e-6
d.backward();assert torch.isfinite(logits.grad).all() and logits.grad[0,-1,1]<0
# CE must still penalize a GT-absent legal label.
absent=logits.detach().clone();absent[:,:,2]+=5
assert losses(absent,truth,allowed,0)[0]>losses(logits.detach(),truth,allowed,0)[0]
cache=Cache('val',SOURCE/'feature_cache');model=Classifier().cuda()
assert sum(p.numel() for p in model.parameters())==6450
changed=0;total=0;max_probability_difference=0.
with torch.inference_mode():
    for st in range(0,len(cache),32):
        ids=np.arange(st,min(st+32,len(cache)));batch=data_batch(cache,ids)
        prob=legal_prob(model(batch['features']),batch['allowed']);local=prob.argmax(-1)
        pred=batch['allowed'].gather(1,local).cpu().numpy()
        changed+=int((pred!=cache.first[ids]).sum());total+=pred.size
        max_probability_difference=max(max_probability_difference,float(np.abs(prob.cpu().numpy()-cache.prob[ids]).max()))
assert changed/total<.001, 'Cached reconstruction differs too much; use FP32 features before training'
batch=data_batch(cache,np.arange(4));original=model(batch['features']).detach()
batch['truth']=torch.zeros_like(batch['truth']);assert torch.equal(original,model(batch['features']).detach())
batch=data_batch(cache,np.arange(4));optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001);curve=[]
for step in range(8):
    optimizer.zero_grad();loss,ce,dice=losses(model(batch['features']),batch['truth'],batch['allowed'],.1)
    assert torch.isfinite(loss);loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters());optimizer.step();curve.append(float(loss.detach()))
assert curve[-1]<curve[0]
result=dict(all_passed=True,parameters=6450,dice_matches_independent_numpy=True,GT_absent_label_penalized_by_CE=True,
    GT_not_model_input=True,finite_gradients=True,small_batch_loss_decreases=True,losses=curve,
    validation_reconstruction_changed_points=changed,validation_points=total,validation_reconstruction_changed_fraction=changed/total,
    max_legal_probability_difference=max_probability_difference,cache_initial_is_reported_separately=True,
    protocol_sha256=sha(ROOT/'protocol.json'))
write_json(ROOT/'preflight.json',result);print(json.dumps(result),flush=True)
