from gate16 import *
import gate16
normal='--xyz' not in sys.argv
source=Path('..',('normal' if normal else 'light')+'_refiner_20261118')
dest=out/('normal3' if normal else 'xyz42');dest.mkdir(exist_ok=True)
sys.path.insert(0,str(source))
from study_common import Cache,batch
from refiner_models import Refiner,forward_batch
def load(split,n):return np.load(source/'feature_cache'/split/(n+'.npy'),mmap_mode='r')
gate16.load=load
def make_b():
 ck=source/'models'/('seed_42' if normal else 'B')/'final_epoch.pth'
 model=Refiner('B').cuda().eval()
 model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
 with torch.inference_mode():
  for split in ['val','test']:
   cache=Cache(split);rows=[]
   for i in range(0,len(cache),32):
    z=batch(cache,np.arange(i,min(len(cache),i+32)),'B')
    allowed=z['allowed'][:,None,:]
    pred=forward_batch(model,z).softmax(-1)
    rows.append((pred.gather(2,allowed.clamp_min(0).expand(-1,409,-1))*(allowed>=0)).cpu().numpy())
   a=np.concatenate(rows)
   assert np.allclose(a.sum(-1),1,atol=1e-5)
   np.save(dest/(split+'_b.npy'),a);print(dest,split,a.shape,flush=True)
if '--reuse' not in sys.argv:make_b()
def inputs(split,visual):
 scores=np.load(dest/(split+'_b.npy'))
 for sl,x,p,q,m in features(split):
  if not visual:
   x[:,:,9:10]=0;x[:,:,12:25]=0;x[:,:,-17]=0
   q=torch.zeros_like(q);m=torch.zeros_like(m)
  b=torch.zeros_like(p)
  ix=torch.tensor(load(split,'candidate_idx')[sl],device='cuda').long()
  b[torch.arange(len(ix),device='cuda')[:,None],ix]=torch.tensor(scores[sl],device='cuda')
  active=b.sum(-1,True)>.5
  top=b.topk(2,-1).values
  x=torch.cat([x,b,top,top[:,:,:1]-top[:,:,1:],-(b*b.clamp_min(1e-8).log()).sum(-1,True),active*(b-p).abs().sum(-1,True),active*(b-q).abs().sum(-1,True),active],-1)
  valid=torch.cat([torch.ones_like(m),active,m],-1)
  yield sl,x,torch.stack([p,b,q],-2),valid
def gate(n):return nn.Sequential(nn.Linear(n,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,3)).cuda()
for name in (['three','pn_b'] if normal else ['three']):
 visual=name=='three'
 rows=[]
 for sl,x,P,m in inputs('val',visual):
  y=torch.tensor(load('val','truth')[sl],device='cuda').long()-torch.tensor(load('val','allowed')[sl,0],device='cuda').long()[:,None]
  rows.append(torch.cat([x,P.gather(-1,y[:,:,None,None].expand(-1,-1,3,1)).squeeze(-1),m],-1))
 data=torch.cat(rows);del rows
 n=data.shape[-1]-6;models=[]
 for seed in seeds:
  torch.manual_seed(seed);g=gate(n);opt=torch.optim.AdamW(g.parameters(),lr=.003)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0002)
  for ep in range(16):
   for ids_ in torch.randperm(len(data),device='cuda').split(32):
    r=data[ids_];w=g(r[:,:,:n]).masked_fill(r[:,:,-3:]==0,-1e5).softmax(-1)
    loss=-(w*r[:,:,n:n+3]).sum(-1).clamp_min(1e-8).log().mean()
    opt.zero_grad();loss.backward();opt.step()
   sched.step()
  assert torch.isfinite(loss)
  models.append(g.eval());print(name,seed,flush=True)
 del data
 torch.save([g.state_dict() for g in models],dest/(name+'.pt'))
 with torch.no_grad():
  weights=[];ys=[]
  for sl,x,P,m in inputs('test',visual):
   ws=torch.stack([g(x).masked_fill(~m,-1e5).softmax(-1) for g in models])
   weights.append(ws.mean(0).cpu().numpy())
   ys.append((ws[...,None]*P).sum(-2).argmax(-1).byte().cpu().numpy())
  np.savez(dest/(name+'.npz'),weights=np.concatenate(weights),pred=np.concatenate(ys,axis=1))
