"""Small controlled correction heads; no ground truth accepted by forward()."""
import math
import torch
from torch import nn


class Refiner(nn.Module):
    def __init__(self,variant):
        super().__init__()
        assert variant in ['A','B','C']
        self.variant=variant
        if variant in ['B','C']:
            self.geometry=nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        width=197+(64 if variant in ['B','C'] else 0)
        self.trunk=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.delta=nn.Linear(64,50)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        if variant=='C':
            self.point_context=nn.Linear(131,64)
            self.part_embedding=nn.Embedding(50,64)
            nn.init.normal_(self.part_embedding.weight,std=.02)
            self.query=nn.Linear(64,64)
            self.key=nn.Linear(64,64)
            self.value=nn.Linear(64,64)
            self.query_norm=nn.LayerNorm(64)
            self.query_output=nn.Linear(64,64)
            nn.init.zeros_(self.query_output.weight);nn.init.zeros_(self.query_output.bias)

    def forward(self,feat,xyz,prob,cat,base,legal50,allowed,geometry=None,context=None):
        features=[feat,xyz,prob,cat[:,None,:].expand(-1,feat.shape[1],-1)]
        if self.variant in ['B','C']:
            local=self.geometry(geometry)
            features.extend([local.max(dim=2).values,local.mean(dim=2)])
        h=self.trunk(torch.cat(features,dim=-1))
        delta=self.delta(h)
        if self.variant=='C':
            point=self.point_context(context)
            initial=self.part_embedding(allowed.clamp_min(0))
            weights=torch.softmax(self.query(initial)@self.key(point).transpose(1,2)/8.,dim=-1)
            query=self.query_output(self.query_norm(initial+weights@self.value(point)))
            scores=h@query.transpose(1,2)/8.
            scores=scores*(allowed>=0)[:,None,:]
            delta=delta.scatter_add(2,allowed.clamp_min(0)[:,None,:].expand(-1,h.shape[1],-1),scores)
        return torch.where(legal50,base+delta,-1e4)


def forward_batch(model,data):
    keys=['feat','xyz','prob','cat','base','legal50','allowed','geometry','context']
    return model(**{k:data[k] for k in keys if k in data})


def loss_for_logits(logits,data):
    ce=torch.nn.functional.cross_entropy(logits.reshape(-1,50),data['truth'].reshape(-1),reduction='none').reshape_as(data['truth'])
    weight=1.+2.*(data['first']!=data['truth']).float()+data['small_gt'].float()
    return (ce*weight).sum()/weight.sum()
