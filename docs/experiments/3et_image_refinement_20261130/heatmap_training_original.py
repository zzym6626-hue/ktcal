"""Frozen STNet + image-conditioned local residual; training data only updates weights."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from torch import nn
from scipy.ndimage import uniform_filter1d
P=Path('/root/autodl-tmp/3et_heatmap_residual_20261130');P.mkdir(exist_ok=True)
class SpatialResidual(nn.Module):
 def __init__(self):
  super().__init__()
  def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.GELU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.GELU())
  self.enc1=block(6,16);self.enc2=block(16,32);self.enc3=block(32,64)
  self.dec2=block(96,32);self.dec1=block(48,16);self.score=nn.Conv2d(16,1,1)
  nn.init.zeros_(self.score.weight);nn.init.zeros_(self.score.bias)
  yy,xx=torch.meshgrid(torch.arange(-16,17),torch.arange(-16,17),indexing='ij');self.register_buffer('xy',torch.stack([xx,yy],0).float())
 def forward(self,x,return_logp=False):
  a=self.enc1(x);b=self.enc2(nn.functional.avg_pool2d(a,2));c=self.enc3(nn.functional.avg_pool2d(b,2))
  d=self.dec2(torch.cat([nn.functional.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
  d=self.dec1(torch.cat([nn.functional.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
  logits=self.score(d)[:,0]-(self.xy**2).sum(0)[None]/72.
  logp=logits.flatten(1).log_softmax(-1)
  delta=logp.exp()@self.xy.flatten(1).T
  return (delta,logp) if return_logp else delta

def patches(path,centers):
 with h5py.File(path,'r') as f: frames=f['frames'][:].astype(np.float32)
 n,t=frames.shape[:2]; coords=centers.reshape(-1,2)
 out=np.empty((n*t,6,33,33),dtype=np.float16)
 off=torch.arange(-16,17,device='cuda',dtype=torch.float32)
 yy,xx=torch.meshgrid(off,off,indexing='ij'); grid0=torch.stack((xx,yy),-1)
 with torch.inference_mode():
  for b in range(0,len(coords),512):
   ids=np.arange(b,min(b+512,len(coords))); ri=ids//t; ti=ids%t
   images=np.concatenate([frames[ri,np.clip(ti+d,0,t-1)] for d in [-1,0,1]],axis=1)
   image=torch.from_numpy(images).cuda(); center=torch.from_numpy(coords[ids]).cuda()
   grid=grid0[None]+center[:,None,None]
   grid=grid/grid.new_tensor([79.,59.])*2-1
   crop=nn.functional.grid_sample(image,grid,align_corners=True,padding_mode='zeros')
   crop=torch.log1p(crop.clamp_min(0))
   out[ids]=crop.cpu().numpy().astype(np.float16)
   if b%32768==0: print('patches',b,'/',len(coords),flush=True)
 del frames
 return out

def metric(pred,labels):
 z=uniform_filter1d(pred,7,axis=1,mode='nearest');e=np.linalg.norm(z-labels,axis=-1)
 return dict(p3=float((e<3).mean()),p5=float((e<5).mean()),p10=float((e<10).mean()),mean_error_px=float(e.mean()))

def main():
 torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)
 a=np.load('/root/autodl-tmp/3et_temporal_refine_20261130/train_predictions.npz');tr=a['predicted'].astype(np.float32);ty=a['labels'].astype(np.float32)*[80,60]
 b=np.load('/root/ktcal_3et_improve_20261130/baseline_capture.npz');vx=b['stnet_raw'].astype(np.float32);vy=b['labels'].astype(np.float32)*[80,60]
 jitter=rng.uniform(-3,3,tr.shape).astype(np.float32);jitter[rng.random(tr.shape[:2])<.5]=0
 centers=tr+jitter
 print('Constructing prediction-centered training crops',flush=True)
 trainpatch=patches('/root/autodl-tmp/TDTracker-main/TDTracker-main/3ET+2025/train_aug.h5',centers)
 print('Constructing validation crops',flush=True)
 valpatch=patches('/root/autodl-tmp/TDTracker-main/TDTracker-main/3ET+2025/test_aug.h5',vx)
 target=torch.from_numpy((ty-centers).reshape(-1,2).astype(np.float32)).cuda()
 model=SpatialResidual().cuda(); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3)
 base=metric(vx,vy);best=base['p3'];history=[dict(epoch=0,metrics=base)];best_epoch=0
 torch.save({'state':model.state_dict(),'epoch':0,'baseline':base},P/'best.pt')
 for epoch in range(1,9):
  for group in opt.param_groups:group["lr"]=2e-5+.5*(3e-4-2e-5)*(1+np.cos(np.pi*(epoch-1)/7))
  start=time.perf_counter();model.train();losses=[]
  for ids in np.array_split(rng.permutation(len(trainpatch)),(len(trainpatch)+255)//256):
   x=torch.from_numpy(trainpatch[ids].astype(np.float32)).cuda();out,logp=model(x,True);gt=target[ids]
   dense_target=(-((model.xy[None]-gt.clamp(-15,15)[:,:,None,None])**2).sum(1)/4.5).flatten(1).softmax(-1)
   loss=nn.functional.smooth_l1_loss(out,gt)+.005*(out**2).mean()-.05*(dense_target*logp).sum(-1).mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(loss.item())
  model.eval();delta=[]
  with torch.inference_mode():
   for begin in range(0,len(valpatch),512):delta.append(model(torch.from_numpy(valpatch[begin:begin+512].astype(np.float32)).cuda()).cpu().numpy())
  predicted=vx+.5*np.concatenate(delta).reshape(vx.shape); m=metric(predicted,vy)
  selected=m['p3']>best and m['mean_error_px']<=base['mean_error_px']
  if selected:
   best=m['p3'];best_epoch=epoch;torch.save({'state':model.state_dict(),'epoch':epoch,'metrics':m,'parameters':sum(p.numel() for p in model.parameters())},P/'best.pt');np.savez_compressed(P/'best_validation.npz',predicted=predicted,labels=vy)
  row=dict(epoch=epoch,loss=float(np.mean(losses)),metrics=m,selected=selected,seconds=time.perf_counter()-start);history.append(row);print(json.dumps(row),flush=True);(P/'history.json').write_text(json.dumps(history,indent=2))
  torch.save({'state':model.state_dict(),'epoch':epoch,'metrics':m},P/'last.pt')
 (P/'summary.json').write_text(json.dumps(dict(best_epoch=best_epoch,best_p3=best,baseline=base,parameters=sum(p.numel() for p in model.parameters()),training_frames=len(trainpatch),validation_frames=len(valpatch),holdout_used=False,offline_future_context=1),indent=2))
if __name__=='__main__':main()
