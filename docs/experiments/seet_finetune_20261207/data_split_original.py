import h5py,numpy as np,json
from pathlib import Path
r=Path('/root/autodl-tmp/seet_finetune_20261207')
p=np.load(r/'seet_train_lossless.npz');x=p['frames_q15'].astype(np.float32)/15;y=p['label']
assert x.shape==(320,100,2,60,80) and np.isfinite(x).all() and np.isfinite(y).all()
assert y.min()>=0 and y.max()<=1
# Fixed contiguous train-only validation block; original official test remains intact.
for name,ids in [('train',np.arange(256)),('val',np.arange(256,320))]:
 with h5py.File(r/(name+'.h5'),'w') as f:
  f.create_dataset('frames',data=x[ids],compression='gzip',compression_opts=1)
  f.create_dataset('label',data=y[ids])
json.dump({'dataset':'SEET','train_indices':list(range(256)),'validation_indices':list(range(256,320)),'seed':42,'official_test_used_for_selection':False,'recording_ids_available':False,'note':'Contiguous sequence split within official training file; recording/subject separation cannot be established from processed files.'},open(r/'split.json','w'),indent=2)
print('Prepared train 256, validation 64; official test untouched',flush=True)
