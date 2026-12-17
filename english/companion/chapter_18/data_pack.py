
"""Versioned synthetic geometry/video/paired-training inputs and provenance."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ..chapter_13.sr import scene,degrade
from ..chapter_10.depth import experiment as depth_experiment
from ..chapter_12.video import experiment as video_experiment

def run(output):
 output.mkdir(parents=True,exist_ok=True);depth_experiment(output/'geometry');video_experiment(output/'video')
 groups={'train':list(range(100,120)),'validation':list(range(200,205)),'test':list(range(300,305))}
 assert len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))
 for split,seeds in groups.items():
  high=np.array([scene(s) for s in seeds]);low=np.array([degrade(a) for a in high]);np.savez(output/f'{split}.npz',scene_seeds=seeds,high=high,low=low)
 files={str(p.relative_to(output)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(output.rglob('*')) if p.is_file() and p.name!='manifest.json' and p.suffix!='.md'}
 comp_dir=Path(__file__).resolve().parents[1]
 generators={f'english/companion/{rel}':hashlib.sha256((comp_dir/rel).read_bytes()).hexdigest() for rel in ['chapter_13/sr.py','chapter_10/depth.py','chapter_12/video.py','chapter_08/registration.py','chapter_07/evaluation.py']}
 manifest={'schema':'generated-imaging-v1','groups':groups,'split_rule':'all patches/degradations of a scene stay in the same split','truth':'procedural scene values and specified geometry/timestamps, not observed-device truth','generator_sha256':generators,'files':files,'distribution':'internally generated companion inputs; publication provenance review tracked separately'}
 (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Data pack:',len(files),'files; disjoint scenes')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
