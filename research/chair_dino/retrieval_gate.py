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

space=out/'retrieval'
def gate(n):return nn.Sequential(nn.Linear(n,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,4)).cuda()
def augmented(split,K,mode):
 prior=np.load(space/f'{split}{K}.npy',mmap_mode='r')
 for sl,x,P,m in inputs(split,True):
  a=torch.tensor(prior[sl],device='cuda')
  top=a.topk(2,-1).values
  extra=torch.cat([a,top,top[:,:,:1]-top[:,:,1:],-(a*a.clamp_min(1e-8).log()).sum(-1,True),(a.unsqueeze(-2)-P).abs().sum(-1)*m],-1)
  if mode=='control':extra.zero_()
  valid=torch.cat([m,torch.full_like(m[:,:,:1],mode=='four')],-1)
  yield sl,torch.cat([x,extra],-1),torch.cat([P,a[:,:,None,:]],-2),valid
for name,K,mode in [('retrieved',0,'four'),('random',1,'four'),('feature',0,'feature')]:
 for _ in range(900):
  if (space/f'test{K}.npy').exists():break
  time.sleep(1)
 rows=[]
 for sl,x,P,m in augmented('val',K,mode):
  y=torch.tensor(load('val','truth')[sl],device='cuda').long()-torch.tensor(load('val','allowed')[sl,0],device='cuda').long()[:,None]
  rows.append(torch.cat([x,P.gather(-1,y[:,:,None,None].expand(-1,-1,4,1)).squeeze(-1),m],-1))
 data=torch.cat(rows);del rows
 n=data.shape[-1]-8;models=[]
 for seed in seeds:
  torch.manual_seed(seed);g=gate(n);opt=torch.optim.AdamW(g.parameters(),lr=.003)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0002)
  for ep in range(16):
   for ids_ in torch.randperm(len(data),device='cuda').split(32):
    r=data[ids_];w=g(r[:,:,:n]).masked_fill(r[:,:,-4:]==0,-1e5).softmax(-1)
    loss=-(w*r[:,:,n:n+4]).sum(-1).clamp_min(1e-8).log().mean()
    opt.zero_grad();loss.backward();opt.step()
   sched.step()
  assert torch.isfinite(loss)
  models.append(g.eval());print(name,seed,flush=True)
 del data
 torch.save([g.state_dict() for g in models],space/(name+'.pt'))
 with torch.no_grad():
  weights=[];ys=[]
  for sl,x,P,m in augmented('test',K,mode):
   ws=torch.stack([g(x).masked_fill(~m,-1e5).softmax(-1) for g in models])
   avg=ws.mean(0)
   assert torch.isfinite(avg).all() and (avg[~m]==0).all()
   weights.append(avg.cpu().numpy())
   ys.append((torch.cat([ws,avg[None]],0)[...,None]*P).sum(-2).argmax(-1).byte().cpu().numpy())
  np.savez(space/(name+'.npz'),weights=np.concatenate(weights),pred=np.concatenate(ys,axis=1))
 print(name,'saved',flush=True)
