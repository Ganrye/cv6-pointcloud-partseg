"""Look up a cached query by split and index. Run from research/chair_dino."""
import argparse,json
from pathlib import Path
import numpy as np
def query(split,index,k=5):
 root=Path('../normal_refiner_20261118/feature_cache')
 bank=Path('all16/retrieval')
 categories=np.load(root/'train/category.npy')
 cat=np.load(root/split/'category.npy')[index]
 pool=np.flatnonzero(categories==cat)
 x=np.load(bank/(split+'_desc.npy'),mmap_mode='r')[index]
 f=np.load(bank/'train_desc.npy',mmap_mode='r')[pool]
 names=json.loads((bank/'index.json').read_text())
 sim=(f@x)/(np.linalg.norm(f,axis=1)*np.linalg.norm(x))
 return [(int(pool[j]),names[pool[j]],float(sim[j])) for j in np.argsort(-sim)[:k]]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--k',type=int,default=5)
 a=p.parse_args()
 for i,n,s in query(a.split,a.index,a.k):print(i,n,round(s,6))
