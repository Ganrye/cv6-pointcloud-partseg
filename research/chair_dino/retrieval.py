from encoder import *
import json,time
torch.set_num_threads(3)
root=Path('../normal_refiner_20261118/feature_cache');out=Path('all16/retrieval');out.mkdir(exist_ok=True)
def get(s,n):return np.load(root/s/(n+'.npy'),mmap_mode='r')
def gpu(x):return torch.as_tensor(x,device='cuda')
splits=['train','val','test']
seen=set();start=time.time()
def vec(X):
 # separately normalize each descriptor block
 return F.normalize(X,dim=1)
def describe(x,f):
 lo=x.amin(1,True);hi=x.amax(1,True)
 xyz=(x-lo)/(hi-lo).clamp_min(1e-5)
 bins=(xyz*9).long().clamp(0,8)
 code=bins[:,:,0]*81+bins[:,:,1]*9+bins[:,:,2]
 grid=torch.zeros(len(x),729,device='cuda').scatter_add_(1,code,torch.ones_like(x[:,:,0]))
 sm=F.avg_pool3d(grid.view(-1,1,9,9,9),3,1,1).flatten(1).sqrt()
 return torch.cat([vec(sm),vec(grid.sqrt())*.5,vec(f.mean(1)),vec(f.amax(1))*.5,vec((hi-lo).squeeze(1))*.7],1)
for s in splits:
 names=[e['object_id'] for e in json.loads((root/s/'manifest.json').read_text())['objects']]
 assert not seen.intersection(names);seen.update(names)
 if s=='train':(out/'index.json').write_text(json.dumps(names))
 if (out/(s+'_desc.npy')).exists():continue
 x=get(s,'points');f=get(s,'features');rows=[]
 for j in range(0,len(x),96):
  rows.append(describe(gpu(x[j:j+96].copy()),gpu(f[j:j+96].copy()).float()).cpu().numpy())
 np.save(out/(s+'_desc.npy'),np.concatenate(rows))
 print(s,len(names),time.time()-start,flush=True)
cat=get('train','category');X=get('train','points');L=get('train','truth');H=get('train','features')
rng=np.random.default_rng(42)
@torch.inference_mode()
def match(x,f,y,h,label):
 n,k=y.shape[:2]
 def align(z):
  low=z.amin(-2,True);span=(z.amax(-2,True)-low).clamp_min(.01)
  return ((z-low)/span-.5)*1.7
 x=align(x);y=align(y)
 # score = cosine - 0.5 squared coordinate distance
 a=F.pad(torch.cat([F.normalize(f.float(),dim=-1),x,-.5*x.square().sum(-1,True),torch.ones_like(x[:,:,:1])],-1),(0,3))
 b=F.pad(torch.cat([F.normalize(h.float(),dim=-1),y,torch.ones_like(y[:,:,:,:1]),-.5*y.square().sum(-1,True)],-1),(0,3))
 sim=torch.matmul(a[:,None].half(),b.half().transpose(-2,-1))
 score,ix=sim.max(-1)
 votes=label.gather(2,ix)
 weights=(score.float()*12).softmax(1)
 return torch.zeros(n,2048,6,device='cuda').scatter_add_(2,votes.transpose(1,2),weights.transpose(1,2))
for s in splits[1:]:
 qcat=get(s,'category');x=get(s,'points');f=get(s,'features')
 train=gpu(np.load(out/'train_desc.npy'));q=gpu(np.load(out/(s+'_desc.npy')))
 ids=np.empty((len(x),10),int)
 for c in range(16):
  a=np.flatnonzero(cat==c);b=np.flatnonzero(qcat==c)
  ids[b,:5]=a[(q[b]@train[a].T).topk(5).indices.cpu().numpy()]
  ids[b,5:]=np.stack([rng.choice(a,5,replace=False) for _ in b])
 assert np.all(cat[ids]==qcat[:,None])
 np.save(out/(s+'_neighbors.npy'),ids)
 results=np.empty((2,len(x),2048,6),'f')
 for j in range(0,len(x),6):
  sl=slice(j,j+6);off=get(s,'allowed')[sl,0].astype(int)
  for k in range(2):
   a=ids[sl,k*5:k*5+5]
   results[k,sl]=match(gpu(x[sl].copy()),gpu(f[sl].copy()),gpu(X[a]),gpu(H[a]),gpu(L[a].astype(int)-off[:,None,None])).cpu().numpy()
  if j%300==0:print(s,j,round(time.time()-start,1),flush=True)
 assert np.allclose(results.sum(-1),1,atol=1e-5)
 for k in range(2):np.save(out/(s+str(k)+'.npy'),results[k])
 print('done',s,time.time()-start,flush=True)
