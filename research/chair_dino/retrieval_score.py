import numpy as np,json,csv
from pathlib import Path
out=Path('all16')
root=Path('../normal_refiner_20261118/feature_cache/test')
def read(k):return np.load(root/(k+'.npy'))
meta=json.loads((root/'manifest.json').read_text())['objects']
cat=read('category');Y=read('truth').astype(int);p=read('prob');o=read('allowed')[:,0,None].astype(int)
N=len(cat);names=[meta[np.flatnonzero(cat==i)[0]]['category'] for i in range(16)]
k=read('num_parts').reshape(-1)
z=np.load(out/'dino_test.npz');d=z['d'];vis=z['c']>0
A=p.argmax(-1)+o;assert (A==read('first')).all()
D=d.argmax(-1)+o
r=np.arange(N)[:,None];idx=read('candidate_idx');mask=np.zeros_like(Y,bool);mask[r,idx]=True
def metrics(t):
 def counts(a):return np.bincount((r*6+a-o).ravel(),minlength=N*6).reshape(N,6)
 n=counts(Y);v=counts(t);tp=counts(np.where(t==Y,Y,o))-0
 tp[:,0]-=(t!=Y).sum(1)
 union=n+v-tp
 iou=np.where(union>0,tp/union.clip(1),1)
 mi=((iou*(np.arange(6)<k[:,None])).sum(1)/k)
 small=(n>0)&(n<=102);sm=(iou*small).sum(1)
 ch=np.array([mi[cat==i].mean() for i in range(16)])
 return np.r_[mi.mean(),ch.mean(),sm.sum()/small.sum(),(t==Y).mean(),ch]*100,mi*100,sm*100,small.sum(1)
dest=out/'normal3'
b=np.zeros_like(p);b[r,idx]=np.load(dest/'test_b.npy')
B=np.where(mask&(b.max(-1)>=p.max(-1)),b.argmax(-1)+o,A)
E=(p+b+d*vis[...,None]).argmax(-1)+o
table=[];stats={};ys={}
def evaluate(name,t,seed='ensemble'):
 a,mi,sm,num=metrics(t)
 table.append([name,seed,*a,int(((t==34)&(Y==34)).sum()),int(((t==34)&(Y!=34)).sum())])
 print(name,seed,a[:4].round(4),table[-1][-2:],flush=True)
 if seed=='ensemble':
  stats[name]=(a,mi,sm,num);ys[name]=t
weights=np.load(dest/'three.npz')['weights']
prob=p*weights[:,:,:1]+b*weights[:,:,1:2]+d*weights[:,:,2:3]
T=prob.argmax(-1)+o
dest=out/'symmetry'
z=np.load(dest/'pairs.npz')
ax=z['score'].argmin(1);ii=np.arange(N)
ids,rel,opp,s=[z[k][ii,ax] for k in ['idx','dist','opp','score']]
other=prob[r,ids];conf=prob.max(2);qconf=other.max(2)
valid=opp&(rel<=.8)&(s[:,None]<=.75)
space=out/'retrieval'
alpha=(valid*np.exp(-.5*(rel/.5)**2)*.5).astype('f')[:,:,None]
def smooth(h):return (h+alpha*(h[r,ids]-h)).argmax(-1)+o
evaluate('three',T)
sym=smooth(prob)
assert np.mean(smooth(prob)!=sym)<1e-5
evaluate('three_sym',sym)
for kk,key in [(0,'nearest'),(1,'uniform')]:
 vote=np.load(space/f'test{kk}.npy',mmap_mode='r')
 evaluate(key,vote.argmax(-1)+o)
for model in ['retrieved','random','feature']:
 z=np.load(space/(model+'.npz'));u=z['weights']
 for seed,pred in zip([42,7,123],z['pred'][:3]):evaluate(model,pred+o,seed)
 vote=np.load(space/('test1.npy' if model=='random' else 'test0.npy'),mmap_mode='r')
 h=p*u[:,:,:1]+b*u[:,:,1:2]+d*u[:,:,2:3]+vote*u[:,:,3:]
 assert ((h.argmax(-1)==z['pred'][3]).mean()>.99999)
 evaluate(model,z['pred'][3]+o)
 evaluate(model+'_sym',smooth(h))
 w=u[:,:,3]
 print('weight',model,w.mean(dtype='d'),w[mask].mean(dtype='d'),w[~mask].mean(dtype='d'))
with open(space/'scores.csv','w',newline='',encoding='utf-8-sig') as f:
 wr=csv.writer(f);wr.writerow(['model','seed','Instance','Class','small','accuracy',*names,'lamp_TP','lamp_FP']);wr.writerows(table)
np.savez_compressed(space/'labels.npz',**ys)
with open(space/'interval.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['model','reference','metric','delta','low','high'])
 for model,ref in [('nearest','uniform'),('retrieved','three'),('retrieved_sym','three_sym'),('retrieved_sym','random_sym'),('retrieved_sym','feature_sym'),('feature_sym','three_sym')]:
  a,mi,sm,num=stats[model];aa,mm,ss,_=stats[ref];diff=mi-mm;ds=sm-ss
  rng=np.random.default_rng(42);stat=np.zeros((3,5000));den=np.zeros(5000)
  for j in range(16):
   ix=rng.choice(np.flatnonzero(cat==j),(5000,int((cat==j).sum())))
   dm=diff[ix];stat[0]+=dm.sum(1)/N;stat[1]+=dm.mean(1)/16
   stat[2]+=ds[ix].sum(1);den+=num[ix].sum(1)
  stat[2]/=den
  for j,key in enumerate(['Instance','Class','small']):
   row=[model,ref,key,a[j]-aa[j],*np.percentile(stat[j],[2.5,97.5])]
   wr.writerow(row);print(model,ref,key,np.round(row[3:],3))
for j in range(16):print(names[j],*[round(stats[n][0][4+j],3) for n in ['uniform','nearest','three_sym','retrieved_sym','random_sym','feature_sym']])
