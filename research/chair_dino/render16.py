from extract import *
import json
out=Path('all16');out.mkdir(exist_ok=True)
def ids(split):
 c=load(split,'category');rng=np.random.default_rng(42)
 if split!='train':return np.arange(len(c))
 ix=np.loadtxt('train_ids.txt',dtype=int)
 assert len(np.unique(ix))==len(ix) and ix.min()>=0 and ix.max()<len(c)
 return ix
@torch.inference_mode()
def predict(xyz):
 x,y,z=xyz[:,None].unbind(-1)
 u=x*ca+z*sa;q=z*ca-x*sa;v=-y*cb+q*sb;dep=q*cb+y*sb
 def span(t):return t.amax(-1,True)-t.amin(-1,True)
 scale=(324/torch.maximum(span(u),span(v))).clamp(max=163.5)
 def pix(t):return ((t-(t.amax(-1,True)+t.amin(-1,True))/2)*scale+168).round().long().flatten(0,1)
 U,V=pix(u),pix(v);idx=V*336+U;dep=dep.flatten(0,1)
 n=len(idx);depth=torch.full((n,336**2),-10.,device='cuda')
 depth.scatter_reduce_(1,(idx[:,:,None]+off).flatten(1),dep[:,:,None].expand(-1,-1,len(off)).flatten(1),'amax')
 vis=(depth.gather(1,idx)-dep<.025).reshape(-1,6,2048)
 im=(145-90*depth).clamp(0,255).floor().view(n,1,336,336)/255
 with torch.autocast('cuda',dtype=torch.bfloat16):f=encode((im-mean)/std,s)
 g=f[torch.arange(n,device='cuda')[:,None],V//14*24+U//14].reshape(-1,6,2048,384)
 return F.normalize((g*vis[...,None]).sum(1),dim=-1).half().cpu().numpy(),vis.sum(1).byte().cpu().numpy()
if __name__=='__main__':
 s={k:v.cuda().float() for k,v in torch.load('dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True).items()}
 mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
 a,b=torch.tensor(views,device='cuda').T[:,:,None];ca,sa,cb,sb=a.cos(),a.sin(),b.cos(),b.sin()
 off=torch.tensor(offset,device='cuda')
 t=time.time()
 for split in ['train','val','test']:
  ix=ids(split);P=load(split,'points');np.save(out/(split+'_ids.npy'),ix)
  for j in range(0,len(ix),64):
   fn=out/f'{split}_{j}.npz'
   if fn.exists():continue
   part=ix[j:j+64]
   d,c=map(np.concatenate,zip(*(predict(torch.tensor(P[part[h:h+8]],device='cuda')) for h in range(0,len(part),8))))
   assert np.isfinite(d).all()
   np.savez(out/'tmp.npz',D=d,C=c);(out/'tmp.npz').replace(fn)
   print(split,j+len(d),len(ix),round(time.time()-t,1),flush=True)
