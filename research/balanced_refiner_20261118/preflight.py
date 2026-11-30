"""Numerical Dice, zero-coefficient equivalence and candidate-only gradients."""
import inspect
import numpy as np
import torch
from study import *

def run():
    seed(42);cache=Cache('train');ids=np.array([0,100,1000,4000]);d=batch(cache,ids,'B');extra=dice_data(cache,ids)
    model=Refiner('B').cuda();logits=forward_batch(model,d)
    old=loss_for_logits(logits,d);total,ce,dice=losses(logits,d,extra,0.)
    assert torch.equal(total,old)
    g0=torch.autograd.grad(old,tuple(model.parameters()),retain_graph=True)
    g1=torch.autograd.grad(total,tuple(model.parameters()),retain_graph=True)
    assert all(torch.equal(a,b) for a,b in zip(g0,g1))
    full=full_probabilities(logits,d,extra);q=full.detach().cpu().numpy();truth=extra['full_truth'].cpu().numpy();allowed=d['allowed'].cpu().numpy();values=[]
    for j in range(len(ids)):
        ds=[]
        for k,part in enumerate(allowed[j]):
            gt=truth[j]==part
            if part>=0 and gt.any():ds.append(1-(2*(q[j,:,k]*gt).sum()+1e-6)/(q[j,:,k].sum()+gt.sum()+1e-6))
        values.append(np.mean(ds))
        outside=np.ones(2048,bool);outside[cache.candidate_idx[ids[j]]]=False
        assert np.array_equal(q[j,outside],cache.prob[ids[j],outside])
        assert len(np.unique(cache.candidate_idx[ids[j]]))==409
    assert abs(float(dice.detach())-np.mean(values))<1e-6
    # Probability overwrite disconnects all frozen source values; only proposal logits receive gradients.
    x=extra['full_prob'].clone().requires_grad_();e={**extra,'full_prob':x}
    v=dice_loss(logits,d,e);gx,gl=torch.autograd.grad(v,[x,logits],allow_unused=True,retain_graph=True)
    assert gx is None and torch.isfinite(gl).all() and gl.abs().sum()>0
    assert not any('truth' in p or 'small' in p for p in inspect.signature(model.forward).parameters)
    d2=dict(d);d2['truth']=torch.roll(d['truth'],1,1);d2['small_gt']=~d['small_gt']
    assert torch.equal(forward_batch(model,d),forward_batch(model,d2))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);initial=float(losses(forward_batch(model,d),d,extra,.3)[0].detach())
    for _ in range(8):
        opt.zero_grad(set_to_none=True);loss=losses(forward_batch(model,d),d,extra,.3)[0];loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    final=float(losses(forward_batch(model,d),d,extra,.3)[0].detach());assert final<initial
    write_json(ROOT/'preflight.json',dict(all_passed=True,protocol_sha256=sha(ROOT/'protocol.json'),lambda_zero_loss_and_grad_exact=True,
        numpy_dice_agreement=True,unselected_probabilities_unchanged=True,frozen_probability_has_no_gradient=True,
        GT_not_forward_input=True,parameters=sum(p.numel() for p in model.parameters()),smoke_initial_loss=initial,smoke_final_loss=final))
    print('Preflight passed',flush=True)

if __name__=='__main__':run()
