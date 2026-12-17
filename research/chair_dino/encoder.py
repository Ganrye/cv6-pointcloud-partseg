from pathlib import Path
import sys
import numpy as np,torch,torch.nn.functional as F
def encode(x,s):
    def linear(x,p):return F.linear(x,s[p+'.weight'],s[p+'.bias'])
    def norm(x,p):return F.layer_norm(x,(384,),s[p+'.weight'],s[p+'.bias'],1e-6)
    a=F.conv2d(x,s['patch_embed.proj.weight'],s['patch_embed.proj.bias'],stride=14).flatten(2).transpose(1,2)
    pos=s['pos_embed']
    grid=pos[:,1:].reshape(1,37,37,384).permute(0,3,1,2)
    pos2=F.interpolate(grid.float(),scale_factor=(24.1/37,24.1/37),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
    x=torch.cat([s['cls_token'].expand(len(x),-1,-1),a],1)+torch.cat([pos[:,:1],pos2],1)
    feats=[]
    for j in range(12):
        p=f'blocks.{j}.'
        q,k,v=linear(norm(x,p+'norm1'),p+'attn.qkv').reshape(len(x),577,3,6,64).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(len(x),577,384)
        x=x+linear(y,p+'attn.proj')*s[p+'ls1.gamma']
        x=x+linear(F.gelu(linear(norm(x,p+'norm2'),p+'mlp.fc1')),p+'mlp.fc2')*s[p+'ls2.gamma']
        if j in (8,11):feats.append(F.normalize(norm(x,'norm')[:,1:].float(),dim=-1))
    return feats[-1]
