"""Post-hoc inference ablation of C's query contribution; no retraining/selection."""
import json
import time
import numpy as np
import torch
from study_common import HERE,Cache,batch,seed,sha,write_json
from refiner_models import Refiner,forward_batch


def main():
    seed();lock=json.loads((HERE/'locked_models.json').read_text())
    info=next(e for e in lock['diagnostic_models'] if e['variant']=='C_final')
    assert sha(HERE/info['checkpoint'])==info['sha256']
    ck=torch.load(HERE/info['checkpoint'],map_location='cpu',weights_only=False)
    model=Refiner('C').cuda().eval();model.load_state_dict(ck['state_dict'])
    cache=Cache('val');ids=np.array([i for i,e in enumerate(cache.entries) if e['partition']=='audit'])
    totals=dict(candidate_points=0,query_changed_labels=0,query_wrong_to_right=0,query_right_to_wrong=0,
        small_candidate_gt_points=0,query_changed_small_true_labels=0,query_fixed_small_true_points=0,query_harmed_small_true_points=0)
    entropy=[];norms=[];directnorms=[]
    with torch.inference_mode():
        for st in range(0,len(ids),32):
            data=batch(cache,ids[st:st+32],'C')
            local=model.geometry(data['geometry'])
            features=[data['feat'],data['xyz'],data['prob'],data['cat'][:,None,:].expand(-1,409,-1),local.max(2).values,local.mean(2)]
            h=model.trunk(torch.cat(features,-1));direct=model.delta(h)
            local_logits=torch.where(data['legal50'],data['base']+direct,-1e4)
            point=model.point_context(data['context']);allowed=data['allowed'];valid=allowed>=0
            initial=model.part_embedding(allowed.clamp_min(0))
            attn=torch.softmax(model.query(initial)@model.key(point).transpose(1,2)/8.,dim=-1)
            query=model.query_output(model.query_norm(initial+attn@model.value(point)))
            scores=h@query.transpose(1,2)/8.;scores=scores*valid[:,None,:]
            reconstructed_delta=direct.scatter_add(2,allowed.clamp_min(0)[:,None,:].expand(-1,409,-1),scores)
            reconstructed=torch.where(data['legal50'],data['base']+reconstructed_delta,-1e4)
            full=forward_batch(model,data)
            assert torch.equal(reconstructed,full)
            old,new=local_logits.argmax(-1),full.argmax(-1);g=data['truth'];small=data['small_gt']
            changed=old!=new;fix=(old!=g)&(new==g);harm=(old==g)&(new!=g)
            totals['candidate_points']+=g.numel();totals['query_changed_labels']+=int(changed.sum())
            totals['query_wrong_to_right']+=int(fix.sum());totals['query_right_to_wrong']+=int(harm.sum())
            totals['small_candidate_gt_points']+=int(small.sum());totals['query_changed_small_true_labels']+=int((changed&small).sum())
            totals['query_fixed_small_true_points']+=int((fix&small).sum());totals['query_harmed_small_true_points']+=int((harm&small).sum())
            ent=-(attn*attn.clamp_min(1e-12).log()).sum(-1)/np.log(2048)
            entropy.extend(ent[valid].cpu().numpy().tolist())
            for j in range(len(g)):
                k=int(valid[j].sum());ss=scores[j,:,:k];dd=direct[j,:,allowed[j,:k]]
                norms.extend(ss.std(-1,correction=0).cpu().numpy().tolist())
                directnorms.extend(dd.std(-1,correction=0).cpu().numpy().tolist())
    result=dict(scope='previous audit only',fixed_checkpoint_sha256=info['sha256'],
        interpretation='C trained weights held fixed; compare full C with its query score removed at inference. Not a retrained architectural ablation and not used for model selection.',
        **totals,query_changed_fraction=totals['query_changed_labels']/totals['candidate_points'],
        query_net_correct=totals['query_wrong_to_right']-totals['query_right_to_wrong'],
        query_net_small_correct=totals['query_fixed_small_true_points']-totals['query_harmed_small_true_points'],
        mean_normalized_attention_entropy=float(np.mean(entropy)),
        mean_query_score_std_across_legal_parts=float(np.mean(norms)),mean_direct_residual_std_across_legal_parts=float(np.mean(directnorms)),
        score_reconstruction_exact=True)
    write_json(HERE/'query_branch_diagnosis.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
