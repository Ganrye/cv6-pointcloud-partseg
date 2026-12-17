from encoder import *
import time
torch.set_num_threads(4)
def load(split,n):return np.load('../light_refiner_20261118/feature_cache/'+split+'/'+n+'.npy',mmap_mode='r')
views=[(0,0),(.78,.28),(1.57,0),(2.5,.35),(3.9,-.3),(5.4,.55)]
dy,dx=np.where(np.indices((9,9)).__sub__(4).__pow__(2).sum(0)<=16)
offset=(dy-4)*336+dx-4
