"""Delayed closed-loop feedback simulation (Chapter 04 optional extension -> Chapter 5 AE bridge).

Simulates a log-exposure controller under a 2-frame pipeline delay to contrast:
  - damped gain (k=0.35): converges smoothly to target 0.18 with zero limit clamping,
  - aggressive gain (k=1.0): oscillates and hits limits under delay=2,
  - infeasible illumination: clamps cleanly at the upper limit (8.0) without diverging.
"""
import argparse,json,math
from pathlib import Path

def update(exposure,measurement,target=.18,k=.35,limits=(.25,8.),confidence=1.):
    lo,hi=limits
    if not 0<lo<=exposure<=hi or not 0<target<1 or not 0<k<=1:raise ValueError('controller configuration')
    if confidence<.5 or measurement is None or not math.isfinite(measurement) or measurement<=0:
        return exposure,'hold-invalid'
    proposed=exposure*2**(k*math.log2(target/measurement))
    return min(hi,max(lo,proposed)),'limited' if proposed<lo or proposed>hi else 'update'

def simulate(k=.35,delay=2,frames=90,infeasible=False):
    if delay<0:raise ValueError('negative delay')
    command=1.;queue=[command]*(delay+1);trace=[]
    for n in range(frames):
        illumination=.2 if n<25 else (.01 if infeasible else .06)
        applied=queue.pop(0);measurement=min(1,applied*illumination)
        confidence=0 if 45<=n<48 else 1
        command,state=update(command,measurement,k=k,confidence=confidence);queue.append(command)
        trace.append({'frame':n,'illumination':illumination,'applied':applied,'measurement':measurement,'next_command':command,'state':state,'confidence':confidence})
    return trace

def experiment(output):
    output.mkdir(parents=True,exist_ok=True);cases={name:simulate(k=k,infeasible=bad) for name,k,bad in [('damped',.35,False),('aggressive',1.,False),('infeasible',.35,True)]}
    assert abs(cases['damped'][-1]['measurement']-.18)<.001
    assert cases['infeasible'][-1]['next_command']==8
    (output/'control.json').write_text(json.dumps(cases,indent=2)+'\n')
    print({name:{'final_error':rows[-1]['measurement']-.18,'limited_frames':sum(r['state']=='limited' for r in rows),'last20_range':max(r['measurement'] for r in rows[-20:])-min(r['measurement'] for r in rows[-20:])} for name,rows in cases.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
