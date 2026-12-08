import h5py,numpy as np,torch
from pathlib import Path
import ktcal_paper.stnet_sequence as s
class Cached(s.FlatH5ChunkDataset):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  with h5py.File(self.path,'r') as f:
   self.x=f['frames'][:].astype(np.float32)/self.input_divisor
   self.y=f[self.label_key][:,:,:2].astype(np.float32)
 def __getitem__(self,i):
  seq,start,n=self.chunks[i]
  assert n==100
  return torch.from_numpy(self.x[seq,start:start+n]),torch.from_numpy(self.y[seq,start:start+n]),torch.ones(n,dtype=torch.bool)
s.FlatH5ChunkDataset=Cached
r=Path('/root/autodl-tmp/seet_finetune_20261207')
print(s.train_stnet_3et(str(r/'train.h5'),str(r/'val.h5'),initialize_from='weights/3et/stnet_best.pt',output=str(r/'backbone'),epochs=20,patience=6,window=100,batch_size=8,lr=5e-5,min_lr=5e-6,weight_decay=1e-4,readout='attention',selection_metric='offline_soft_ma11',temporal_spatial_kernel=1,input_divisor=1.,device='cuda',threads=4,seed=42),flush=True)
