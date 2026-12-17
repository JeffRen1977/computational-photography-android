"""Linear CCM fit and scene/illuminant transfer; synthetic chart ground truth."""
import argparse,json
from pathlib import Path
import numpy as np
from ..chapter_03.isp import encode_srgb

def fit_ccm(camera,target,ridge=0.):
    x=np.asarray(camera,float);y=np.asarray(target,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or np.linalg.matrix_rank(x)<3 or ridge<0 or not np.isfinite(x+y).all():raise ValueError('calibration design')
    return np.linalg.solve(x.T@x+ridge*np.eye(3),x.T@y).T

def experiment(output):
    rng=np.random.default_rng(602);matrix=np.array([[1.1,-.06,-.04],[-.03,1.08,-.05],[-.02,-.08,1.1]])
    train=rng.uniform(.05,.8,(24,3));target=train@matrix.T;fit=fit_ccm(train,target)
    held=rng.uniform(.05,.8,(12,3));truth=held@matrix.T;mixed=held*np.array([1.3,1,.7])
    wrong=fit_ccm(encode_srgb(train),encode_srgb(target));report={}
    for name,out in [('held_linear',held@fit.T),('mixed_unadapted',mixed@fit.T),('encoded_fit_applied_linear',held@wrong.T)]:report[name]={'linear_rmse':float(np.sqrt(np.mean((out-truth)**2))),'display_rmse':float(np.sqrt(np.mean((encode_srgb(out)-encode_srgb(truth))**2)))}
    assert report['held_linear']['linear_rmse']<1e-12 and report['mixed_unadapted']['linear_rmse']>.05
    output.mkdir(parents=True,exist_ok=True);np.savez(output/'chart.npz',train_camera=train,train_target=target,held_camera=held,held_target=truth,matrix=fit)
    (output/'color.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
