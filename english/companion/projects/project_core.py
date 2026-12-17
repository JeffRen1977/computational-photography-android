"""Completed P02: static denoising versus reference-time motion fidelity."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from ..chapter_09.burst import generate,reconstruct

def run(output):
 output.mkdir(parents=True,exist_ok=True);rows=[];fingerprints={}
 for split,seed in [('development',1005),('heldout-a',1105),('heldout-b',1205)]:
  a,m,t=generate(seed,motion=True);fingerprints[split]=hashlib.sha256(a.tobytes()+m.tobytes()+t.tobytes()).hexdigest()
  for name,n,align,robust,tau in [('single',1,False,False,.06),('direct',9,False,False,.06),('aligned',9,True,False,.06),('reject-all',9,True,True,0.),('intervention',9,True,True,.06)]:
   times=[]
   for _ in range(3):
    start=time.perf_counter_ns();o,v,s=reconstruct(a[:n],m[:n],align,robust,tau);times.append((time.perf_counter_ns()-start)/1e6)
   region=np.zeros(v.shape,bool);region[8:14,12:20]=True;bg=v&~region
   rows.append({'split':split,'method':name,'N':n,'tau':tau,'background_mse':float(np.mean((o[bg]-t[bg])**2)), 'object_mse':float(np.mean((o[region]-t[region])**2)), 'valid_fraction':float(v.mean()),'mean_accepted':float(s['counts'].mean()),'input_bytes':int(a[:n].nbytes),'median_cpu_ms':float(np.median(times))})
   np.save(output/f'{split}-{name}.npy',o)
 artifact={'input_sha256':fingerprints,'configuration':'tau=.06 frozen after development; first9 frames, frame0 target','domain':'synthetic linear same-exposure RGB','rows':rows}
 (output/'results.json').write_text(json.dumps(artifact,indent=2)+'\n')
 lines=['# Completed P02 reference experiment','', 'Hypothesis: registered averaging reduces background noise, while reference-consistent rejection preserves a moving object. Development seed1005 fixes tau=.06; held-out scene seeds1105/1205 are not used for tuning. All inputs are deterministic synthetic observations with clean reference-time truth.','', '| Split | Method | Background MSE | Object MSE | Accepted | CPU ms |','|---|---|---:|---:|---:|---:|']
 lines += [f"| {r['split']} | {r['method']} | {r['background_mse']:.6g} | {r['object_mse']:.6g} | {r['mean_accepted']:.3f} | {r['median_cpu_ms']:.3f} |" for r in rows]
 lines += ['', 'Unsuccessful trials are retained: direct averaging misregisters texture; aligned averaging blends moving objects; tau0 discards candidate frames and retains single-frame noise. The intervention trades accepted frame count for reference-time fidelity. This is not an observed-device night-mode benchmark.', '', 'Resource boundary: three process-only wall-clock calls, no warmup or acquisition; NumPy arrays use float64. Input payload is not peak memory. Timing is machine-dependent. Input hashes are in results.json. Reproduce with `PYTHONPATH=english python3 -m companion.projects.project_core --output /tmp/p02`; compare numerical fields and array hashes, excluding runtime. Another reviewer has not yet reproduced this package.', '', 'Project milestones: proposal with hypothesis and fixed regions; baseline artifact; development intervention; frozen held-out evaluation; final defense explaining failure, uncertainty and resources. Grade implementation40%, evidence35%, interpretation25%. Reject a held-out tuning claim or a display-versus-linear metric comparison.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');print('P02:',len(rows),'comparisons;',fingerprints)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
