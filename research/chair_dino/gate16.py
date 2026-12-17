from heads16 import *
def features(split):
 z=np.load(out/f'dino_{split}.npz');d=z['d'];c=z['c']
 for j in range(0,len(d),32):
  sl=slice(j,j+32)
  def a(k):return torch.tensor(load(split,k)[sl],device='cuda')
  p=a('prob').float();q=torch.tensor(d[sl],device='cuda');v=torch.tensor(c[sl],device='cuda').float()[...,None]
  xyz=a('points').float();cat=a('category').long()
  kn=torch.cdist(xyz,xyz).topk(16,largest=False).indices
  row=torch.arange(len(kn),device='cuda')[:,None,None]
  rel=xyz[row,kn]-xyz[:,:,None]
  geom=torch.cat([rel.abs().mean(2),rel.mean(2),rel.norm(dim=-1).amax(-1,True)],-1)
  def feat(r,b):
   top,ix=r.topk(2,-1);major=ix[:,:,:1]
   return torch.cat([r,top,top[:,:,:1]-top[:,:,1:],b.gather(-1,major),-(r*r.clamp_min(1e-8).log()).sum(-1,True),r[row,kn].mean(2).gather(-1,major)],-1)
  x=torch.cat([feat(p,q),feat(q,p),v/6,xyz,geom*10,(p-q).abs().sum(-1,True),F.one_hot(cat,16).float()[:,None,:].expand(-1,2048,-1)],-1)
  yield sl,x,p,q,v>0
def net(n):return nn.Sequential(nn.Linear(n,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1),nn.Sigmoid()).cuda()
def wait(s):
 for i in range(600):
  if (out/f'dino_{s}.npz').exists():time.sleep(1);return
  time.sleep(1)
if __name__=='__main__':
 wait('val')
 rows=[]
 for sl,x,p,q,m in features('val'):
  y=torch.tensor(load('val','truth')[sl],device='cuda').long()-torch.tensor(load('val','allowed')[sl,0],device='cuda').long()[:,None]
  rows.append(torch.cat([x,p.gather(-1,y[...,None]),q.gather(-1,y[...,None]),m.float()],-1))
 data=torch.cat(rows);del rows
 n=data.shape[-1]-3
 models=[]
 for seed in seeds:
  torch.manual_seed(seed);g=net(n);opt=torch.optim.AdamW(g.parameters(),lr=.003)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0002)
  for ep in range(16):
   for ids_ in torch.randperm(len(data),device='cuda').split(32):
    r=data[ids_];w=g(r[:,:,:n]).squeeze(-1)*r[:,:,-1]
    loss=-((1-w)*r[:,:,-3]+w*r[:,:,-2]).clamp_min(1e-8).log().mean()
    opt.zero_grad();loss.backward();opt.step()
   sched.step()
  models.append(g.eval());print('gate',seed,loss.item())
 del data
 torch.save([g.state_dict() for g in models],out/'gates.pt')
 wait('test')
 with torch.no_grad():
  weights=[]
  for sl,x,p,q,m in features('test'):
   weights.append(torch.stack([g(x)*m for g in models]).squeeze(-1).cpu().numpy())
  np.save(out/'weights.npy',np.concatenate(weights,axis=1))
 print('done')
