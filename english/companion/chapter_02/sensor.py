"""T03 RAW normalization and nonnegative shot/read-noise fit (Lab L02.2 & L02.4)."""
import argparse
import json
from pathlib import Path
import numpy as np

def normalize(codes, black, white):
    """Normalize a 2D Bayer RAW array to linear [0, 1] scale using a 2x2 black pattern (Eq 2-8).

    Args:
        codes: 2D array of raw sensor DN values, shape (H, W).
        black: 4-element or 2x2 array of per-phase black levels matching `codes`'s top-left origin.
        white: Scalar saturation level (white > black for every Bayer phase).

    Returns:
        normalized: Float64 array of shape (H, W) with `(codes - black) / (white - black)`.
            Negative below-black values are preserved (not clipped to 0) so dark-frame
            means remain unbiased.
        valid: Boolean mask of shape (H, W), True where `codes` is finite and strictly `< white`.
    """
    x=np.asarray(codes,float); b=np.asarray(black,float).reshape(2,2)
    if x.ndim!=2 or not np.isfinite(b).all() or np.any(white<=b):raise ValueError('levels/shape')
    # Broadcast the 2x2 black-level pattern across (H, W) via modulo-2 row/column phase indexing.
    bb=b[np.arange(x.shape[0])[:,None]%2,np.arange(x.shape[1])[None,:]%2]
    valid=np.isfinite(x)&(x<white)
    return (x-bb)/(white-bb), valid

def fit_noise(mean,variance):
    """Fit nonnegative Poisson-Gaussian noise parameters `Var = K * mean + var_r` (Eq 2-11).

    Solves `y = a * x + b` subject to `a >= 0` and `b >= 0` by evaluating the two boundary
    rays (`b = 0` or `a = 0`) plus the interior OLS solution when both estimates are nonnegative,
    picking the feasible candidate with minimum sum of squared residuals.
    """
    x=np.asarray(mean,float);y=np.asarray(variance,float)
    if x.shape!=y.shape or x.ndim!=1 or len(x)<3 or np.ptp(x)<=0 or not np.isfinite(x+y).all() or np.any(y<0):raise ValueError('noise fit contract')
    A=np.column_stack([x,np.ones_like(x)]);a,b=np.linalg.lstsq(A,y,rcond=None)[0]
    # Boundary candidates enforce a >= 0, b >= 0 when unconstrained OLS yields a negative slope or intercept.
    candidates=[(max(0,float(x@y/(x@x))),0.),(0.,max(0,float(y.mean())))]
    if a>=0 and b>=0:candidates.append((float(a),float(b)))
    a,b=min(candidates,key=lambda v:np.sum((A@v-y)**2))
    return {'shot_dn':a,'read_variance_dn2':b,'residual_rmse_dn2':float(np.sqrt(np.mean((A@[a,b]-y)**2)))}

def experiment(output, pairs_csv=None):
    import csv
    eng_dir=Path(__file__).resolve().parents[2]
    rows=list(csv.DictReader(open(pairs_csv or (eng_dir/'data/captures/ch02_a17/temporal-pairs.csv'))));fits=[]
    isos=sorted({int(r['iso']) for r in rows})
    for iso in isos:
        for phase in range(4):
            selected=[r for r in rows if int(r['iso'])==iso and int(r['phase'])==phase and abs(float(r['pair_mean_difference_dn']))<8 and float(r.get('saturated_fraction',0))<0.001]
            if len(selected)>=3:
                fits.append({'iso':iso,'phase':phase,'rows':len(selected),**fit_noise([float(r['mean_black_subtracted_dn']) for r in selected],[float(r['pair_noise_variance_dn2']) for r in selected])})
    rng=np.random.default_rng(303);mu=np.array([10,50,100,200.]);truth=.2*mu+4
    fit=fit_noise(mu,truth);assert abs(fit['shot_dn']-.2)<1e-12 and abs(fit['read_variance_dn2']-4)<1e-10
    samples=rng.normal(100,np.sqrt(24),size=(4000,2));observed=float(np.var(samples[:,0]-samples[:,1],ddof=1)/2)
    assert abs(observed-24)<2
    output.mkdir(parents=True,exist_ok=True)
    report={'synthetic_exact_fit':fit,'independent_pair_variance':observed,'observed_local_fits':fits,'observed_selection':'same-setting pairs, |mean difference|<8 DN on 12-bit scale; illustrative threshold, not calibration certification','normalized_variance_rule':'divide variance by (white-black)^2, not white-black','unfamiliar_case':'phase-specific black [63,65,64,66], white 511, odd crop and clipped code'}
    (output/'sensor.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
