"""T09 linear radiance fusion with explicit invalid output and reference fallback.

Implements the companion HDR route (Sec L08.1):
  - Valid sample range: (0.005, 0.99) across all 3 linear RGB channels.
  - Radiance normalization: L_k = y_k / t_k (in response units per ms, Eq. 8-1).
  - Global translation alignment via registration.estimate() / inverse remap().
  - Motion rejection threshold: tau = 0.02 /ms (max-channel difference vs. reference).
  - Explicit reference fallback (norm[0]) and boolean valid mask (count > 0).
  - Display tone mapping: z / (z + 0.05) followed by sRGB encoding.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .registration import estimate,remap
from ..chapter_03.isp import encode_srgb

def display(radiance):
    """Apply fixed Reinhard tone curve z/(z+0.05) and sRGB encoding for display-domain evaluation."""
    z=np.maximum(np.asarray(radiance,float),0)
    return encode_srgb(z/(z+.05))

def fuse(frames,times,valid=None,align=True,reject=True,tau=.02):
    """Fuse (K, H, W, 3) linear RGB exposures with masking, alignment, and motion fallback.

    Returns (radiance_out, valid_out, state_dict), where state_dict has 'counts',
    'inconsistent', and per-frame 'shifts'. Pixels with count == 0 fall back to frame 0
    normalized radiance while reporting valid_out == False.
    """
    a=np.asarray(frames,float);t=np.asarray(times,float)
    if a.ndim!=4 or a.shape[-1]!=3 or len(t)!=len(a) or np.any(t<=0) or not np.isfinite(t).all():raise ValueError('HDR input/exposure')
    # Sample validity mask: finite and strictly inside (0.005, 0.99) in all 3 RGB channels
    mask=np.isfinite(a).all(axis=-1)&(a>.005).all(axis=-1)&(a<.99).all(axis=-1)
    if valid is not None:mask&=np.asarray(valid,bool)
    # Normalize each frame by its exposure time t_k (ms) -> radiance in /ms
    norm=a/t[:,None,None,None];aligned=[norm[0]];masks=[mask[0]];shifts=[{'dx':0,'dy':0,'success':True}]
    for k in range(1,len(a)):
        # Estimate integer global shift (dx, dy) using reference and source validity masks
        e=estimate(norm[0],norm[k],reference_valid=mask[0],source_valid=mask[k]) if align else {'dx':0,'dy':0,'success':True}
        # Inverse remap: output[y, x] samples source[y+dy, x+dx]; drop frame k if alignment failed
        b,m=remap(norm[k],e['dx'],e['dy'],mask[k]);m&=e['success'];aligned.append(b);masks.append(m);shifts.append(e)
    aligned=np.asarray(aligned);masks=np.asarray(masks);inconsistent=np.zeros_like(masks)
    if reject:
        # Reject extra-frame samples whose normalized radiance differs from frame 0 by > tau /ms
        inconsistent[1:]=(abs(aligned[1:]-aligned[0]).max(axis=-1)>tau)&masks[0]&masks[1:]
        masks[1:]&=~inconsistent[1:]
    # Average valid normalized frames; fall back to frame 0 where count == 0 (invalid recovery)
    count=masks.sum(axis=0);out=np.sum(np.where(masks[...,None],aligned,0),axis=0)/np.maximum(count,1)[...,None]
    out[count==0]=norm[0][count==0]
    return out,count>0,{'counts':count,'inconsistent':inconsistent,'shifts':shifts}

def generate(seed=609,motion=False):
    """Generate a 24x32x3 2-frame exposure pair (2 ms, 8 ms) with optional 6x8 local motion block."""
    rng=np.random.default_rng(seed);truth=rng.uniform(.01,.28,size=(24,32,3));frames=[];masks=[]
    for k,t in enumerate([2.,8.]):
        s=truth.copy()
        # Local moving object (6x8 = 48 pixels) in frame 1 only
        if motion and k:s[8:14,12:20]=.07
        # Shift source by (-2*k, 0), scale by exposure t, add sigma=0.002 response noise, and clip to [0, 1]
        image,m=remap(s,-2*k,0);frames.append(np.clip(image*t+rng.normal(0,.002,image.shape),0,1));masks.append(m)
    return np.array(frames),np.array(masks),truth

def experiment(output):
    """Run static and motion ablations (direct, aligned, fallback) plus all-clipped check; write hdr.json."""
    output.mkdir(parents=True,exist_ok=True);report={}
    for name,motion in [('static',False),('motion',True)]:
        frames,m,truth=generate(motion=motion);report[name]={}
        for label,align,reject in [('direct',False,False),('aligned',True,False),('fallback',True,True)]:
            start=time.perf_counter();out,v,s=fuse(frames,[2,8],m,align,reject);elapsed=time.perf_counter()-start
            # Evaluate linear radiance RMSE (/ms) and sRGB display RMSE separately on valid pixels v
            report[name][label]={'linear_radiance_rmse':float(np.sqrt(np.mean((out[v]-truth[v])**2))),
              'encoded_display_rmse':float(np.sqrt(np.mean((display(out[v])-display(truth[v]))**2))),
              'valid_fraction':float(v.mean()),'rejected_samples':int(s['inconsistent'].sum()),'shifts':s['shifts'],'process_ms':elapsed*1000}
        np.savez(output/f'{name}-inputs.npz',frames=frames,times=[2,8],valid=m,truth=truth)
    # Verify all-saturated bracket marks every pixel invalid (valid_pixels == 0)
    out,v,s=fuse(np.ones((2,24,32,3)),[2,8]);assert not v.any()
    report['all_clipped']={'valid_pixels':int(v.sum()),'display_fallback_only':True}
    report['display_contract']='fixed tone z/(z+.05) then sRGB; encoded targets/outputs compared separately from radiance on same validity'
    (output/'hdr.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
