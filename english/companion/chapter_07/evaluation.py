"""T07 paired scene evaluation and bootstrap uncertainty.

Implements:
  - box3(): 3x3 uniform box filter with replicated ('edge') borders.
    (Distinct from iqa_tuning.lowpass_3x3_mirror(), which uses [1,2,1]/4 non-repeating mirror borders.)
  - mse(): common-mask MSE enforcing matching shapes, a non-empty 2D boolean mask, and finite values.
    (Metadata/domain checks are left as a student extension in Lab L07.)
  - paired_interval(): scene-level paired difference Delta = A - B and percentile bootstrap 95% CI.
  - experiment(): 12-scene synthetic evaluation demonstrating full-image vs. edge-ROI sign reversal.
"""
import argparse,json,time
from pathlib import Path
import numpy as np

def box3(a):
    """Apply a 3x3 uniform box filter with endpoint-replicated border padding."""
    x=np.asarray(a,float);p=np.pad(x,((1,1),(1,1))+((0,0),)*(x.ndim-2),mode='edge')
    return sum(p[r:r+x.shape[0],c:c+x.shape[1]] for r in range(3) for c in range(3))/9

def mse(output,target,mask):
    """Compute MSE (Eq. 7-1) over boolean mask; reject shape mismatch, empty mask, or non-finite values."""
    a=np.asarray(output,float);b=np.asarray(target,float);m=np.asarray(mask,bool)
    if a.shape!=b.shape or m.shape!=a.shape[:2] or not m.any() or not np.isfinite(a[m]+b[m]).all():raise ValueError('evaluation contract')
    return float(np.mean((a[m]-b[m])**2))

def paired_interval(a,b,seed=703,repeats=2000):
    """Compute mean paired difference (a - b) and 95% bootstrap percentile CI over scenes (Eq. 7-5)."""
    delta=np.asarray(a,float)-np.asarray(b,float)
    if delta.ndim!=1 or len(delta)<3 or not np.isfinite(delta).all():raise ValueError('independent scene pairs required')
    rng=np.random.default_rng(seed);means=delta[rng.integers(0,len(delta),(repeats,len(delta)))].mean(axis=1)
    return {'mean_delta_a_minus_b':float(delta.mean()),'bootstrap_95_percentile':np.quantile(means,[.025,.975]).tolist(),'scene_pairs':len(delta)}

def experiment(output):
    """Run 12-scene paired evaluation comparing unfiltered noisy input against box3 smoothing."""
    raw=[];smooth=[];edges_raw=[];edges_smooth=[];durations=[];groups=[]
    for seed in range(12):
        # Generate a 24x32 linear scalar scene with varying step-edge column, contrast, and vertical sine phase
        rng=np.random.default_rng(700+seed);y,x=np.indices((24,32))
        edge_column=12+seed%8
        contrast=.35+.02*seed
        phase=seed*.37
        truth=.15+.01*(seed%4)+contrast*(x>edge_column)+.08*np.sin(y*(.15+.01*seed)+phase)
        noisy=truth+rng.normal(0,.06,truth.shape)
        # Evaluate both the full 24x32 frame and a 4-column band straddling the step edge
        mask=np.ones(truth.shape,bool);edge=(x>=edge_column-1)&(x<=edge_column+2)
        groups.append({'scene_id':f'generated-{seed:02}','noise_seed':700+seed,
                       'edge_column':edge_column,'contrast':contrast,'phase':phase})
        # Warm up 3x before timing box3 only (no acquisition or device timing)
        for _ in range(3):box3(noisy)
        t=time.perf_counter_ns();out=box3(noisy);durations.append((time.perf_counter_ns()-t)/1e6)
        raw.append(mse(noisy,truth,mask));smooth.append(mse(out,truth,mask));edges_raw.append(mse(noisy,truth,edge));edges_smooth.append(mse(out,truth,edge))
    # Delta = raw - smooth: positive means box3 lowers MSE; negative means box3 increases MSE (hurts edges)
    report={'full':paired_interval(raw,smooth),'edge':paired_interval(edges_raw,edges_smooth),'scene_mse':{'single':raw,'smooth':smooth},'scene_groups':groups,'sampling_scope':'12 distinct generated scene configurations; no real-scene population claim','processing_ms_median':float(np.median(durations)),'timing_boundary':'box3 only, 3 warmups each input; no acquisition or device timing','model_array_bytes':24*32*8,'domain':'linear normalized scalar, fixed per-scene full/edge ROIs, same paired inputs'}
    assert report['edge']['mean_delta_a_minus_b']<0
    output.mkdir(parents=True,exist_ok=True);(output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
