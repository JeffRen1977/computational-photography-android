
"""Versioned synthetic geometry/video/paired-training inputs and provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from ..chapter_13.sr import scene, degrade
from ..chapter_10.depth import experiment as depth_experiment
from ..chapter_12.video import experiment as video_experiment


def verify_manifest(output: Path) -> dict:
    """Verify SHA-256 checksums and disjoint scene splits for an existing data pack."""
    manifest = json.loads((output / "manifest.json").read_text())
    all_seeds = sum(manifest["groups"].values(), [])
    assert len(set(all_seeds)) == len(all_seeds), "Scene seeds must be disjoint across splits"
    for rel, meta in manifest["files"].items():
        path = output / rel
        assert path.exists(), f"Missing file in manifest: {rel}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"SHA-256 mismatch for {rel}"
    for split, seeds in manifest["groups"].items():
        npz = np.load(output / f"{split}.npz")
        assert np.array_equal(npz["scene_seeds"], seeds), f"Seed mismatch in {split}.npz"
        assert np.isfinite(npz["high"]).all() and np.isfinite(npz["low"]).all(), f"Non-finite values in {split}.npz"
        assert npz["high"].shape[0] == len(seeds) and npz["low"].shape[0] == len(seeds)
    return {"verified_files": len(manifest["files"]), "disjoint_scenes": len(all_seeds), "schema": manifest["schema"]}


def run(output, verify: bool = False):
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
 if verify:
  print('Verified:',json.dumps(verify_manifest(output)))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--verify',action='store_true',help='Re-verify manifest SHA-256 checksums, array finiteness, and disjoint splits after generation.')
 args=p.parse_args()
 run(args.output,verify=args.verify)
