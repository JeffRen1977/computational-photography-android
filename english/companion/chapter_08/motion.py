"""T08 global/tile registration with bidirectional and residual confidence."""
import argparse,json
from pathlib import Path
import numpy as np
from .registration import estimate,remap

def bidirectional(reference,source,radius=3,max_residual=.04):
    forward=estimate(reference,source,radius);back=estimate(source,reference,radius)
    consistency=float(np.hypot(forward['dx']+back['dx'],forward['dy']+back['dy']))
    forward.update({'backward':back,'consistency_pixels':consistency})
    forward['success']=bool(forward['success'] and back['success'] and consistency<=.5 and forward['score']<=max_residual)
    return forward

def tile_motion(reference,source,tile=16,radius=2):
    a=np.asarray(reference,float);b=np.asarray(source,float);h,w=a.shape[:2];rows=[]
    for y in range(0,h-tile+1,tile):
        for x in range(0,w-tile+1,tile):
            e=bidirectional(a[y:y+tile,x:x+tile],b[y:y+tile,x:x+tile],radius)
            rows.append({'origin_xy':[x,y],'size':tile,**e})
    return rows

def experiment(output):
    rng=np.random.default_rng(804);a=rng.random((32,48));b,m=remap(a,-1,0);b[:16,16:32],_=remap(a[:16,16:32],1,0);b[16:32,32:48]=rng.random((16,16))
    glob=bidirectional(a,b);tiles=tile_motion(a,b);periodic=np.tile(np.arange(4)%2,(24,8));amb=bidirectional(periodic,periodic)
    assert not amb['success'];assert any(not r['success'] for r in tiles)
    output.mkdir(parents=True,exist_ok=True);np.savez(output/'motion-inputs.npz',reference=a,source=b)
    (output/'motion.json').write_text(json.dumps({'global':glob,'tiles':tiles,'periodic_ambiguity':amb,'limits':'tile translations, no dense occlusion reconstruction; partial tiles omitted'},indent=2)+'\n');print({'global':glob,'tiles':tiles})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
