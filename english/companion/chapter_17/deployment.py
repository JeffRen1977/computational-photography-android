"""T17 actual CPU quantized matrix execution with float nonlinear/bias boundaries."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
from ..chapter_14.learning import forward, train
from ..chapter_13.sr import dataset, scene, degrade, patches, assemble

def load(path):
    record=json.loads(Path(path).read_text())
    if record.get('schema')!='book-tanh-sr-v1':raise ValueError('model schema')
    model={k:np.asarray(record['weights'][k],float) for k in ('W1','W2')}
    if model['W1'].shape!=(10,16) or model['W2'].shape!=(17,4) or not all(np.isfinite(v).all() for v in model.values()):raise ValueError('model weights')
    return model

def quantize_model(model,calibration):
    """Quantize the 10->16->4 SR MLP using calibration patch activations.

    - Input activations (columns 0..8, excluding trailing bias column 9): unsigned 8-bit
      [0, 255] with zero-point z = 0 and scale `maximum / 255`.
    - Hidden tanh activations: symmetric signed 8-bit [-127, 127] with fixed scale `1 / 127`.
    - Weights (W1[:-1] shape (9, 16), W2[:-1] shape (16, 4)): per-output-channel symmetric
      signed int8 [-127, 127]; biases (last row) stay float64.
    """
    a=np.asarray(calibration,float);maximum=float(np.max(a[:,:9]))
    if not np.isfinite(a).all() or maximum<=0:raise ValueError('calibration range')
    q={'schema':'book-tanh-sr-quant-v1','activation_scale':maximum/255,'hidden_scale':1/127,'weights':{},'scales':{},'bias':{}}
    for name in ('W1','W2'):
        w=model[name][:-1];scale=np.maximum(abs(w).max(axis=0)/127,1e-12)
        q['weights'][name]=np.clip(np.rint(w/scale),-127,127).astype(int).tolist();q['scales'][name]=scale.tolist();q['bias'][name]=model[name][-1].tolist()
    return q

def infer_quantized(x,q):
    """Run integer-emulated inference on (N, 10) patches and count clipped input samples.

    Uses nearest ties-to-even (`np.rint`) before clamping to [0, 255] (Equation 17-1 with z=0),
    int32 matrix accumulation for both layers, float tanh + bias + residual `x[:, 4]` addition.
    Returns `(out, clipped)` where `out` has shape (N, 4) and `clipped` counts out-of-range
    input patch elements before clamping.
    """
    if q.get('schema')!='book-tanh-sr-quant-v1' or q['activation_scale']<=0:raise ValueError('quantized schema')
    a=np.asarray(x,float);sx=q['activation_scale'];raw=np.rint(a[:,:9]/sx);clipped=int(((raw<0)|(raw>255)).sum())
    qi=np.clip(raw,0,255).astype(np.int32);w1=np.asarray(q['weights']['W1'],np.int32);w2=np.asarray(q['weights']['W2'],np.int32)
    hidden=np.tanh((qi@w1)*sx*np.asarray(q['scales']['W1'])+q['bias']['W1'])
    qh=np.clip(np.rint(hidden/q['hidden_scale']),-127,127).astype(np.int32)
    out=a[:,4,None]+(qh@w2)*q['hidden_scale']*np.asarray(q['scales']['W2'])+q['bias']['W2']
    return out,clipped

def timing(fn,warmup=10,repeats=100):
    for _ in range(warmup):fn()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter_ns();fn();values.append((time.perf_counter_ns()-start)/1e6)
    return {'warmup':warmup,'repeats':repeats,'median_ms':float(np.median(values)),'p90_ms':float(np.quantile(values,.9)),'max_ms':float(max(values))}

def _load_or_train(model_path: Path | None, eng_dir: Path) -> tuple[dict, str]:
    default_ckpt = eng_dir / "models/t15/checkpoint.json"
    if model_path is not None:
        return load(model_path), str(model_path)
    if default_ckpt.exists():
        return load(default_ckpt), str(default_ckpt)
    x_tr, y_tr = dataset(range(100, 120))
    x_va, y_va = dataset(range(200, 205))
    model, _, info = train(x_tr, y_tr, x_va, y_va)
    return model, f"trained_in_memory:chapter_14.learning.train(seed=1505,selected_epoch={info['selected_epoch']})"

def experiment(output, model_path=None):
    eng_dir=Path(__file__).resolve().parents[2]
    model,model_source=_load_or_train(Path(model_path) if model_path is not None else None,eng_dir);cal=np.concatenate([patches(degrade(scene(s))) for s in range(400,405)])
    normal=quantize_model(model,cal);dark=quantize_model(model,cal*.3);rows=[]
    for seed in range(300,305):
        high=scene(seed);low=degrade(high);x=patches(low);ref=forward(x,model)[0]
        for name,q in [('calibrated',normal),('dark_calibration',dark)]:
            pred,count=infer_quantized(x,q);out=assemble(pred,low.shape)
            rows.append({'scene':seed,'method':name,'max_abs_vs_float':float(abs(pred-ref).max()),'mse_vs_float':float(np.mean((pred-ref)**2)),'mse_vs_target_interior':float(np.mean((out[2:-2,2:-2]-high[2:-2,2:-2])**2)),'clipped_patch_samples':count,'patch_samples':int(x[:,:9].size)})
    first=patches(degrade(scene(300)));timings={'float_numpy':timing(lambda:forward(first,model)),'quantized_numpy':timing(lambda:infer_quantized(first,normal))}
    assert sum(r['clipped_patch_samples'] for r in rows if r['method']=='dark_calibration')>0
    output.mkdir(parents=True,exist_ok=True);(output/'quantized-model.json').write_text(json.dumps(normal,indent=2)+'\n')
    report={'actual_backend':'NumPy CPU uint8/int8 matrix products with int32 accumulation; float tanh/bias/residual/dequantization','model_source':model_source,'rounding':'nearest ties-to-even, saturation at quantized bounds','calibration_scene_seeds':list(range(400,405)),'evaluation_scene_seeds':list(range(300,305)),'rows':rows,'timing':timings,'timing_boundary':'warm process-only function calls; no model loading, acquisition or backend conversion','integer_bounds':{'first_dot':9*255*127,'head_dot':16*127*127}}
    (output/'deployment.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,default=None,help='Optional path to a book-tanh-sr-v1 checkpoint JSON (trains deterministically via chapter_14.learning if absent).')
    args=p.parse_args()
    experiment(args.output,model_path=args.model)
