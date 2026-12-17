import numpy as np,json,csv
from pathlib import Path
o=Path('all16/retrieval');root=Path('../normal_refiner_20261118/feature_cache')
z=np.load(o/'labels.npz');y=np.load(root/'test/truth.npy')
base=z['three_sym'];new=z['retrieved_sym']
print('fix harm',((base!=y)&(new==y)).sum(),((base==y)&(new!=y)).sum())
for s in ['val','test']:
 ids=np.load(o/(s+'_neighbors.npy'));a=np.load(o/(s+'_desc.npy'));b=np.load(o/'train_desc.npy')
 assert all(len(set(i[:5]))==5 for i in ids)
 print(s,np.mean([np.dot(q,b[t]) for q,t in zip(a,ids[:,0])]),np.max([np.dot(q,b[t]) for q,t in zip(a,ids[:,0])]))
 if s=='test':
  names=json.load(open(o/'index.json'));items=json.load(open(root/s/'manifest.json'))['objects']
  with open(o/'matches.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow(['query','category','rank','neighbor','similarity'])
   for i,it in enumerate(items):
    for j,t in enumerate(ids[i,:5]):w.writerow([it['object_id'],it['category'],j+1,names[t],np.dot(a[i],b[t])/2.99])
  for i in [524,535,1856]:
   print(i,[(z[m][i]==y[i]).mean() for m in ['nearest','three_sym','retrieved_sym']])
