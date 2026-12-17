"""Completed P03: padded offline frame replay into frozen quantized SR."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from ..chapter_15.replay import Ledger,Buffer
from ..chapter_17.deployment import load,infer_quantized
from ..chapter_14.learning import forward
from ..chapter_13.sr import scene,degrade,patches,assemble

def run(output, t15_path=None, t17_path=None):
 eng_dir=Path(__file__).resolve().parents[2]
 output.mkdir(parents=True,exist_ok=True);model=load(t15_path or (eng_dir/'models/t15/checkpoint.json'));q=json.loads(Path(t17_path or (eng_dir/'models/t17/quantized-model.json')).read_text());results=[];buffers=[]
 def process(frame,payload):
  if frame==302:raise RuntimeError('injected inference failure')
  before=time.perf_counter_ns();low=np.frombuffer(payload,np.uint8).reshape(12,12)/255.;x=patches(low);pred,clips=infer_quantized(x,q);elapsed=(time.perf_counter_ns()-before)/1e6;ref=forward(x,model)[0];high=scene(frame);image=assemble(pred,low.shape)
  results.append({'frame':frame,'copied_input_sha256':hashlib.sha256(payload).hexdigest(),'max_abs_vs_same_input_float':float(abs(pred-ref).max()),'target_linear_mse_interior':float(np.mean((image[2:-2,2:-2]-high[2:-2,2:-2])**2)),'clipped_patch_samples':clips,'copy_excluded_processing_ms':elapsed,'input_backing_bytes':12*16,'copied_bytes':len(payload),'output_float64_bytes':int(image.nbytes)})
  return frame
 ledger=Ledger(2,5,process)
 for seed in range(300,305):
  low=np.uint8(np.rint(degrade(scene(seed))*255));storage=bytearray(12*16)
  for y in range(12):storage[y*16:y*16+12]=low[y].tobytes()
  buffer=Buffer(seed,bytes(storage),12,12,16);buffers.append(buffer)
  if seed==303:ledger.image(buffer,seed);continue
  if seed%2:ledger.image(buffer,seed);ledger.result(seed,seed,seed+.1)
  else:ledger.result(seed,seed,seed);ledger.image(buffer,seed+.1)
 ledger.expire(310);ledger.reset()
 # Recovery uses a fresh lifecycle/session and a new owned buffer.
 b=Buffer(400,bytes(range(144)),12,12,12);buffers.append(b);ledger.result(304,400,311);ledger.image(b,311)
 assert all(b.close_count==1 for b in buffers) and any(t['state']=='processing-error' for t in ledger.trace)
 artifact={'scope':'offline generated linear scalar bytes; not physical YUV/radiance or live camera capture','results':results,'trace':list(ledger.trace),'close_counts':[b.close_count for b in buffers],'bounds':{'pending_images':2,'pending_results':2,'dedup_history':128,'trace_ring':256},'failure_cases':'302 processing error;303 missing result timeout; then reset and recovery','timing':'decode/patch/quantized processing only, plane copy and float comparison excluded'}
 (output/'results.json').write_text(json.dumps(artifact,indent=2)+'\n')
 lines=['# Completed P03 replay/deployment exemplar','','Hypothesis: timestamp association, padded-plane copying and frozen-model inference can preserve numerical behavior while every buffer is released through failures and restart. Inputs are generated scalar linear response encoded into byte planes, not physical YUV.','', '| Frame | Error vs same-input float | Target interior MSE | Process ms |','|---|---:|---:|---:|']
 lines += [f"| {r['frame']} | {r['max_abs_vs_same_input_float']:.6g} | {r['target_linear_mse_interior']:.6g} | {r['copy_excluded_processing_ms']:.4f} |" for r in results]
 lines+=['', 'Unsuccessful trials: injected frame302 inference failure emits no output but releases its buffer; orphan303 expires; reset clears pending association and a fresh session processes again. Every owned buffer closes exactly once. Numerical comparisons use the copied bytes as both float and quantized inputs, avoiding an unfair comparison against different input precision.', '', 'A sustained1000-frame replay check bounds deduplication to128 entries and trace retention to256 events, in addition to both pending queues. Very old duplicates beyond that history require the session timestamp contract; the ledger does not promise unlimited deduplication. Full logs should be streamed externally for long runs.', '', 'Reproduce `PYTHONPATH=english python3 -m companion.projects.project_systems --output /tmp/p03`. Verify release/error/timeout/recovery traces and numerical fields; timings are machine-dependent. Native C++ inference was separately verified in E05; E02 built the APK, while E03 live execution remains pending hardware. Peer project reproduction remains pending.', '', 'Milestones: specify ownership/model/input contract; submit replay baseline; add inference; inject failure/resource pressure; defend numerical fidelity and timing boundary. Grade contracts40%, trace/results35%, explanation25%. No power or live FPS claim follows from this offline package.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');print('P03:',len(results),'outputs;',artifact['close_counts'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
