import json,time,sys
from pathlib import Path
import h5py,numpy as np,torch
from torch import nn
from ktcal_paper.combined_3et import load_stnet_checkpoint,load_matcher_checkpoint,SCALE
from ktcal_paper.offline_experiment import predict_views,average_views
from ktcal_paper.offline_batch import OfflineBatchTracker
from ktcal_paper.image_refinement import load_heatmap,load_cnn,post_smooth
from ktcal_paper.evaluation_protocol import summarize_pixel_errors
from scripts.evaluate_seet import build_parser,tracker_options,validate_args
r=Path('/root/autodl-tmp/seet_historical_epoch1_20261208');torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
a=build_parser().parse_args(['--matcher','weights/3et/matcher_best.pt','--heatmap-checkpoint','weights/3et/local_heatmap.pt','--cnn-checkpoint','weights/3et/local_cnn.pt']);views=validate_args(a)
m,_,div=load_stnet_checkpoint(r/'backbone/best.pt','cuda');matcher,_=load_matcher_checkpoint(a.matcher,'cuda')
tracker=OfflineBatchTracker(matcher,**tracker_options(a))
def dataset(name):
 with h5py.File(r/(name+'.h5'),'r') as f:x=torch.from_numpy(f['frames'][:]);y=f['label'][:]*SCALE
 cache=r/(name+'_raw.npz')
 if cache.exists():raw=np.load(cache)['raw']
 else:
  with torch.inference_mode():
   p=average_views(predict_views(m,x,views,'cuda',div,8,.65),list(range(10)),method='median')
   raw=np.concatenate([tracker.track(x[i:i+1],p[i:i+1])[0] for i in range(len(x))])
  np.savez_compressed(cache,raw=raw,labels=y)
 offsets=torch.arange(-16,17,device='cuda',dtype=torch.float32);yy,xx=torch.meshgrid(offsets,offsets,indexing='ij');grid0=torch.stack((xx,yy),-1)
 def patches(centers):
  chunks=[];flat=x.reshape(-1,2,60,80);c=centers.reshape(-1,2)
  for begin in range(0,len(c),512):
   ids=np.arange(begin,min(begin+512,len(c)));rec,t=ids//100,ids%100
   img=torch.cat([flat[rec*100+np.clip(t+d,0,99)] for d in (-1,0,1)],1).cuda()
   center=torch.tensor(c[ids],device='cuda',dtype=torch.float32)
   grid=(grid0[None]+center[:,None,None])/center.new_tensor([79.,59.])*2-1
   crop=nn.functional.grid_sample(img,grid,align_corners=True,padding_mode='zeros')
   chunks.append(torch.log1p(crop.clamp_min(0)).half().cpu())
  return torch.cat(chunks)
 # Fixed augmented copy, centers remain strictly training-derived.
 noise=np.random.uniform(-3,3,raw.shape).astype(np.float32);noise[np.random.rand(*raw.shape[:2])<.5]=0
 centers=raw+noise if name=='train' else raw
 out=patches(centers);return out,torch.from_numpy((y-centers).reshape(-1,2)).float(),raw,y
tr,ty,_,_=dataset('train');va,vy,raw,y=dataset('val');del m,matcher,tracker;torch.cuda.empty_cache()
import hashlib
audit={}
for name,tensor in [('train',tr),('val',va)]:
 old=tensor.numpy();new=np.load('/root/autodl-tmp/ktcal_seet_github_retrain_20261208/corrected/training/cache/'+name+'_patches.npy',mmap_mode='r')
 audit[name]=dict(shape=list(old.shape),different_values=int(np.count_nonzero(old!=new)),total_values=int(old.size),max_difference=float(np.max(np.abs(old.astype(np.float32)-new.astype(np.float32)))))
(r/'crop_comparison.json').write_text(json.dumps(audit,indent=2));print('ORIGINAL_CROP_AUDIT',json.dumps(audit),flush=True)
h=load_heatmap(a.heatmap_checkpoint,'cuda');c=load_cnn(a.cnn_checkpoint,'cuda')
opt=torch.optim.AdamW(list(h.parameters())+list(c.parameters()),lr=1e-4,weight_decay=1e-3)
@torch.inference_mode()
def score():
 h.eval();c.eval();out=[]
 for b in range(0,len(va),256):
  z=va[b:b+256].cuda().float();out.append((.5*h(z)+.25*c(z)).cpu().numpy())
 p=post_smooth(raw+np.concatenate(out).reshape(raw.shape),15,2)
 return summarize_pixel_errors(p/SCALE,y/SCALE)
best=score();hist=[dict(epoch=0,validation=best,selected=True)];bestepoch=0
print('REFINER_INITIAL',json.dumps(hist[-1]),flush=True)
for epoch in range(1,2):
 h.train();c.train();losses=[]
 for ids in torch.randperm(len(tr)).split(256):
  z=tr[ids].cuda().float();target=ty[ids].cuda();dh=h(z);dc=c(z)
  loss=nn.functional.smooth_l1_loss(.5*dh+.25*dc,target)+.005*(dh.square().mean()+dc.square().mean())
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(h.parameters())+list(c.parameters()),5);opt.step();losses.append(loss.item())
 v=score();selected=(v['p3']>best['p3'] or (v['p3']==best['p3'] and v['mean_error_px']<best['mean_error_px']))
 if selected:
  best=v;bestepoch=epoch
  for model,name,arch in [(h,'local_heatmap','local_heatmap_v1'),(c,'local_cnn','local_cnn_v1')]:
   torch.save(dict(schema=1,architecture=arch,model_state_dict=model.state_dict(),training_epoch=epoch,dataset='SEET',selection_split='official_train_last64_sequences',test_used_for_selection=False),r/(name+'.pt'))
 row=dict(epoch=epoch,loss=float(np.mean(losses)),validation=v,selected=selected);hist.append(row);print(json.dumps(row),flush=True)
 (r/'refiner_history.json').write_text(json.dumps(hist,indent=2))
(r/'refiner_selection.json').write_text(json.dumps(dict(epoch=bestepoch,validation=best,adapted_refiners=bestepoch>0),indent=2))
