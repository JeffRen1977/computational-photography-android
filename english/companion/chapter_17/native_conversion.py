"""Convert the validated quantized graph to a native C++ CPU executable."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
import numpy as np
from .deployment import infer_quantized, experiment as deployment_experiment
from ..chapter_13.sr import patches, degrade, scene

def header(q):
 if q.get('schema')!='book-tanh-sr-quant-v1':raise ValueError('conversion schema')
 lines=[]
 for name,value in [('activation_scale',q['activation_scale']),('hidden_scale',q['hidden_scale'])]:
  if not np.isfinite(value) or value<=0:raise ValueError('scale')
  lines.append(f'constexpr double {name}={value:.17g};')
 for name,value,shape,kind in [('W1',q['weights']['W1'],(9,16),'int'),('W2',q['weights']['W2'],(16,4),'int'),('S1',q['scales']['W1'],(16,),'double'),('S2',q['scales']['W2'],(4,),'double'),('B1',q['bias']['W1'],(16,),'double'),('B2',q['bias']['W2'],(4,),'double')]:
  a=np.asarray(value)
  if a.shape!=shape or not np.isfinite(a).all() or (kind=='int' and (np.any(abs(a)>127) or np.any(a!=np.rint(a)))):raise ValueError('native tensor contract')
  def brace(v):return '{'+','.join(brace(x) if np.ndim(x) else (str(int(x)) if kind=='int' else f'{x:.17g}') for x in v)+'}'
  lines.append(f'constexpr {kind} {name}'+''.join(f'[{n}]' for n in shape)+'='+brace(a)+';')
 return '\n'.join(lines)+'\n'

def run(output, model_path=None):
 if not shutil.which('g++'):raise RuntimeError('g++ unavailable')
 comp_dir=Path(__file__).resolve().parent;eng_dir=comp_dir.parents[1]
 output.mkdir(parents=True,exist_ok=True)
 default_q=eng_dir/'models/t17/quantized-model.json'
 if model_path is not None:
  model_path=Path(model_path)
 elif default_q.exists():
  model_path=default_q
 else:
  prep_dir=output/'_t17_prep'
  deployment_experiment(prep_dir)
  model_path=prep_dir/'quantized-model.json'
 q=json.loads(model_path.read_text());(output/'model.h').write_text(header(q));source=(comp_dir/'native_backend.cpp').resolve();exe=(output/'native-sr').resolve()
 command=['g++','-std=c++17','-O2','-I',str(output.resolve()),str(source),'-o',str(exe)];r=subprocess.run(command,capture_output=True,text=True);assert r.returncode==0,r.stderr
 rows=[]
 for seed in range(300,305):
  x=patches(degrade(scene(seed)));input_path=(output/f'input-{seed}.bin').resolve();out_path=(output/f'output-{seed}.bin').resolve();x.astype('<f8').tofile(input_path)
  r=subprocess.run([str(exe),str(input_path),str(out_path),str(len(x))],capture_output=True,text=True);assert r.returncode==0,r.stderr
  actual=np.fromfile(out_path,dtype='<f8').reshape(len(x),4);expected,count=infer_quantized(x,q);error=float(abs(actual-expected).max());assert error<1e-10
  timing=json.loads(r.stdout);assert timing['clipped_samples']==count
  rows.append({'scene':seed,'max_abs_vs_quant_numpy':error,**timing})
 report={'backend':'native C++17 CPU, no external accelerator runtime','compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'platform':platform.platform(),'compile_command':command,'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'header_sha256':hashlib.sha256((output/'model.h').read_bytes()).hexdigest(),'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'rows':rows,'timing_boundary':'native infer only; input/model loading, process startup and file writing excluded; 1000 sustained calls after10 warmups','binary_contract':'local little-endian float64 patch rows with10 inputs and4 output phases'}
 (output/'native-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--model',type=Path,default=None,help='Optional path to a book-tanh-sr-quant-v1 JSON (runs deployment.experiment into <output>/_t17_prep if absent).')
 args=p.parse_args()
 run(args.output,model_path=args.model)
