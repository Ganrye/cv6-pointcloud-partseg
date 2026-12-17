from render16 import *
from torch import nn
seeds=[42,7,123]
def head(k):return nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,k)).cuda()
def chunks(split):
 for j in range(0,len(ids(split)),64):
  fn=out/f'{split}_{j}.npz'
  for _ in range(300):
   if fn.exists():break
   time.sleep(1)
  with np.load(fn) as z:yield j,z['D'],z['C']
def meta(split):
 return json.loads(Path('../light_refiner_20261118/feature_cache',split,'manifest.json').read_text())['objects']
if __name__=='__main__':
 seen=set()
 for split in ['train','val','test']:
  m=meta(split);names={m[i]['object_id'] for i in ids(split)}
  print(split,len(names),len(names&seen));assert not names&seen;seen.update(names)
 ix=ids('train');cat=load('train','category')[ix]
 Xall=np.empty((len(ix),2048,384),dtype='float16')
 for j,d,c in chunks('train'):Xall[j:j+len(d)]=d
 nets={}
 for i in range(16):
  ii=ix[cat==i];offset=int(load('train','allowed')[ii[0],0]);k=int(load('train','num_parts')[ii[0]].item())
  X=torch.tensor(Xall[cat==i],device='cuda').float()
  T=torch.tensor(load('train','truth')[ii],device='cuda').long()-offset
  mu=X.mean((0,1));std=X.std((0,1)).clamp_min(1e-5);X=(X-mu)/std
  models=[]
  for seed in seeds:
   torch.manual_seed(seed);model=head(k)
   opt=torch.optim.AdamW(model.parameters(),lr=.002)
   sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.0001)
   for ep in range(20):
    for b in torch.randperm(len(X),device='cuda').split(8):
     loss=F.cross_entropy(model(X[b]).flatten(0,1),T[b].flatten())
     opt.zero_grad();loss.backward();opt.step()
    sched.step()
   models.append(model.eval())
  nets[i]=(mu,std,models,k)
  torch.save((mu,std,[m.state_dict() for m in models],k),out/f'head{i}.pt')
  print(i,len(ii),k,flush=True)
 del Xall
 with torch.no_grad():
  for split in ['val','test']:
   cat=load(split,'category');D=np.zeros((len(cat),2048,6),'f');C=np.zeros((len(cat),2048),'uint8')
   for j,x,c in chunks(split):
    C[j:j+len(c)]=c
    for i in np.unique(cat[j:j+len(c)]):
     r=np.flatnonzero(cat[j:j+len(c)]==i);mu,std,models,k=nets[i]
     a=(torch.tensor(x[r],device='cuda').float()-mu)/std
     D[j+r,:,:k]=torch.stack([m(a).softmax(-1) for m in models]).mean(0).cpu().numpy()
   assert np.allclose(D.sum(-1),1,atol=1e-5)
   np.savez(out/f'dino_{split}.npz',d=D,c=C);print(split,'done')
