"""Shared inverse remap: output[y,x] samples source[y+dy,x+dx]."""
import argparse,json
from pathlib import Path
import numpy as np

def remap(source,dx,dy,source_valid=None):
    a=np.asarray(source,float);h,w=a.shape[:2]
    yy,xx=np.indices((h,w));xx=xx+dx;yy=yy+dy
    inside=(xx>=0)&(yy>=0)&(xx<=w-1)&(yy<=h-1)
    x0=np.floor(np.clip(xx,0,w-1)).astype(int);y0=np.floor(np.clip(yy,0,h-1)).astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    fx=xx-x0;fy=yy-y0;out=np.zeros_like(a);mask=inside.copy()
    valid=np.ones((h,w),bool) if source_valid is None else np.asarray(source_valid,bool)
    if valid.shape!=(h,w) or not np.isfinite([dx,dy]).all():raise ValueError('remap contract')
    for y,x,weight in [(y0,x0,(1-fx)*(1-fy)),(y0,x1,fx*(1-fy)),(y1,x0,(1-fx)*fy),(y1,x1,fx*fy)]:
        out+=a[y,x]*(weight[...,None] if a.ndim==3 else weight)
        mask&=valid[y,x]|(weight==0)
    out[~mask]=0
    return out,mask

def estimate(reference,source,radius=3,reference_valid=None,source_valid=None):
    ref=np.asarray(reference,float);src=np.asarray(source,float)
    if ref.shape!=src.shape or ref.ndim not in (2,3):raise ValueError('alignment shape')
    h,w=ref.shape[:2]
    if min(h,w)<=2*radius+3:raise ValueError('insufficient interior')
    common=np.zeros((h,w),bool);common[radius:h-radius,radius:w-radius]=True
    if reference_valid is not None:common&=reference_valid
    scores=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            a,m=remap(src,dx,dy,source_valid);m&=common
            if m.sum()<16:continue
            scores.append((float(np.mean(abs(ref[m]-a[m]))),dx,dy,int(m.sum())))
    if not scores:return {'dx':0,'dy':0,'success':False,'reason':'insufficient overlap','overlap':0}
    scores.sort();best=scores[0];margin=scores[1][0]-best[0] if len(scores)>1 else 0
    texture=float(np.std(ref[common])) if common.any() else 0
    return {'dx':best[1],'dy':best[2],'success':bool(texture>.01 and margin>.001),
            'score':best[0],'margin':margin,'overlap':best[3],'texture':texture,'reason':'thresholded texture and runner-up margin'}

def experiment(output):
    rng=np.random.default_rng(505);ref=rng.random((24,32));src,m=remap(ref,-2,1);e=estimate(ref,src,source_valid=m)
    assert (e['dx'],e['dy'],e['success'])==(2,-1,True)
    ambiguous=estimate(np.ones_like(ref),np.ones_like(ref));assert not ambiguous['success']
    output.mkdir(parents=True,exist_ok=True);(output/'registration.json').write_text(json.dumps({'translation':e,'constant_ambiguity':ambiguous},indent=2)+'\n');print(e)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
