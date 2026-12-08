import json
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from scripts.verify_3et import filter_refined_records,score_pixels
from scripts.evaluate_training_statistics import TRAIN_LENGTHS
from ktcal_paper.combined_3et import _sha256,load_stnet_checkpoint
from ktcal_paper.offline_experiment import spatial_view,undo_view

folder=Path('/root/autodl-tmp/ktcal_github_retrain_20261208')
p=folder/'train.json'
deadline=time.time()+3600
while not p.exists():
    if time.time()>deadline: raise TimeoutError('Training statistics did not finish')
    time.sleep(20)
time.sleep(3)
r=json.loads(p.read_text())
saved=np.load(p.with_suffix('.npz'))
raw=saved['ktcal_raw'];labels=saved['labels'].astype(np.float64)*[80.,60.]
mask=saved['real_mask'];c=r['config']
filtered=filter_refined_records(raw,c['median_window'],c['gaussian_sigma'])
metric=score_pixels(filtered[mask],labels[mask])
for key,val in metric.items():
    assert abs(val-r['metrics']['ktcal'][key])<1e-5,(key,val,r['metrics']['ktcal'][key])
assert mask.sum()==256628 and mask.size==260800
assert r['tracker_stats']['frames']==260800 and r['tracker_stats']['small_fusion_calls']==0
assert sum(r['tracker_stats']['tier%d'%i] for i in (1,2,3))==260800
augmentation_masks=[np.zeros_like(mask) for _ in range(4)]
unique_masks=[np.zeros_like(mask) for _ in range(4)]
row=0
for n in TRAIN_LENGTHS:
    m=n//50
    for v in range(4):
        first=row+v*m
        augmentation_masks[v][first:first+m]=mask[first:first+m]
        unique_masks[v][first:first+m]=mask[first:first+m]
        unique_masks[v][first+1:first+m,:50]=False
    row+=4*m
assert row==2608 and all(z.sum()==33557 for z in unique_masks)
names=['original','xflip','yflip','rotation']
breakdown={name:dict(window_occurrences=score_pixels(filtered[a],labels[a]),
    unique_frames_first_window_occurrence=score_pixels(filtered[u],labels[u]))
    for name,a,u in zip(names,augmentation_masks,unique_masks)}

torch.set_num_threads(4)
model,_,divisor=load_stnet_checkpoint(c['stnet'],c['device'])
views=[tuple(map(int,v.split(':'))) for v in c['views'].split(',')]
ids=np.unique(np.linspace(0,2607,12,dtype=int))
with h5py.File(c['h5'],'r') as f:
    selected=torch.from_numpy(f['frames'][ids])
pred=[]
with torch.inference_mode():
    for image in selected:
        image=image[None].to(c['device'])/divisor
        outputs=[]
        for view in views:
            lx,ly=model(spatial_view(image,view))
            px=torch.softmax(lx/c['temperature'],-1)
            py=torch.softmax(ly/c['temperature'],-1)
            xy=torch.stack(((px*torch.arange(80,device=c['device'])).sum(-1),
                            (py*torch.arange(60,device=c['device'])).sum(-1)),-1).cpu().numpy()
            outputs.append(undo_view(xy,view))
        pred.append(np.median(np.stack(outputs),axis=0))
diff=float(abs(np.concatenate(pred)-saved['stnet_raw'][ids]).max())
assert diff<1e-3,diff
weights={key:_sha256(c[key]) for key in ('stnet','matcher','heatmap_checkpoint','cnn_checkpoint')}
assert weights['stnet']==r['stnet_sha256'] and weights['matcher']==r['matcher_sha256']
assert weights['heatmap_checkpoint']==r['refinement_sha256']['heatmap']
assert weights['cnn_checkpoint']==r['refinement_sha256']['cnn']
assert r['h5_sha256']=='228b3bf77284587783c5ed1726e213f8799134edd48f665ade6546686b88b9a6'
out=dict(passed=True,independent_numpy_filter_and_pixel_metrics=metric,
    independent_torch_decoder_sample_windows=ids.tolist(),decoder_max_error_px=diff,
    weight_sha256=weights,augmentation_breakdown=breakdown,
    training_required_for_statistics=False,weights_modified=False,
    original_unique_scoring_rule='First containing 100-frame window per source frame, original augmentation only',
    note='Augmented overlapping training-window statistics are not independent generalization results')
(folder/'train_verified.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(out,indent=2),flush=True)
