from encoder import *
torch.set_num_threads(4)
dest=Path('all16/symmetry');dest.mkdir(exist_ok=True)
x=np.load('../normal_refiner_20261118/feature_cache/test/points.npy')
@torch.inference_mode()
def match(t):
 dist=torch.cdist(t,t)
 scale=dist.topk(6,largest=False).values[:,:,-1].median(1).values.clamp_min(.005)
 del dist
 res=[]
 for axis in [0,2]:
  coord=t[:,:,axis]
  center=(coord.amax(1)+coord.amin(1))*.5
  def search(center):
   u=t.clone();u[:,:,axis]=2*center[:,None]-coord
   return torch.cdist(u,t).min(2)
  for _ in range(3):
   d,i=search(center)
   pair=coord.gather(1,i)
   good=(d<scale[:,None]*1.5)&((coord-center[:,None])*(pair-center[:,None])<0)
   mid=((coord+pair)/2).masked_fill(~good,float('nan')).nanmedian(1).values
   center=torch.where(good.sum(1)>512,mid,center)
  d,i=search(center)
  h=(coord-center[:,None]);opp=(h*h.gather(1,i)<0)&(h.abs()>scale[:,None]*.5)
  rel=d/scale[:,None]
  score=rel.clamp_max(2).mean(1)
  res.append((i,rel,opp,score,center))
 return [torch.stack(k,1).cpu().numpy() for k in zip(*res)]
allrows=[match(torch.tensor(x[j:j+32],device='cuda')) for j in range(0,len(x),32)]
np.savez(dest/'pairs.npz',**{k:np.concatenate(v) for k,v in zip(['idx','dist','opp','score','center'],zip(*allrows))})
print('pairs saved',len(x))
