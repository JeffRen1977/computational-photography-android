# Chapter 18 Companion Code (`data_pack.py`)

**Optional Data-Pack Utility (No Required Lab or Device Capture Dataset)**

## 1. Purpose of `data_pack.py`

Chapter 18 (*Frontier Platforms: Wearable AI, XR, Physical AI, and Autonomous Systems*) has **no required lab** and **no physical capture folder**. Its companion module [`data_pack.py`](data_pack.py) is the shared, deterministic, **versioned synthetic data-pack generator** reused by Chapters 10, 13, and Appendix A project runners (for example, `P04`).

It illustrates three core evaluation-integrity practices emphasized in Chapter 18 (Section 18.6):

1. **Disjoint Scene-Level Splits (Avoiding Pseudoreplication):** Groups procedural super-resolution scenes into strictly non-overlapping `train` (`100–119`), `validation` (`200–204`), and `test` (`300–304`) sets (`30` scenes total), keeping every patch and degradation of a given scene in the same split.
2. **Self-Contained Geometry & Video Sub-Packs:** Invokes `chapter_10.depth.experiment` and `chapter_12.video.experiment` to generate matching synthetic stereo geometry and video-stabilization inputs alongside paired high/low-resolution `.npz` arrays.
3. **Explicit Provenance & SHA-256 Manifests:** Writes `manifest.json` (`schema = "generated-imaging-v1"`) containing SHA-256 checksums and byte sizes for every output file plus SHA-256 hashes of the five generator source scripts (`chapter_13/sr.py`, `chapter_10/depth.py`, `chapter_12/video.py`, `chapter_08/registration.py`, and `chapter_07/evaluation.py`), explicitly labeling truth as procedural/synthetic rather than observed device ground truth.

## 2. File Map

| Path | Role |
| --- | --- |
| [`data_pack.py`](data_pack.py) | Main CLI generating `geometry/`, `video/`, `train.npz`, `validation.npz`, `test.npz`, and `manifest.json`, with optional `--verify` (`verify_manifest`) to re-check SHA-256 digests, array finiteness, shapes, and disjoint scene seeds. |
| [`../chapter_10/depth.py`](../chapter_10/depth.py) | Imported generator producing synthetic rectified stereo geometry artifacts under `<output>/geometry/`. |
| [`../chapter_12/video.py`](../chapter_12/video.py) | Imported generator producing synthetic causal vs. lookahead stabilization artifacts under `<output>/video/`. |
| [`../chapter_13/sr.py`](../chapter_13/sr.py) | Imported procedural `scene(seed)` and `degrade(high)` functions generating paired `high`/`low` arrays saved in `{train,validation,test}.npz`. |

*Note: Chapter 18 has no committed capture directory and no external Google Drive archive.*

## 3. How to Run `data_pack.py`

Run from the repository root (Python 3.9+, NumPy only; completely offline):

```bash
# Generate the versioned synthetic data pack (default usage referenced in Chapter 18)
PYTHONPATH=english python3 -m companion.chapter_18.data_pack --output /tmp/p04-data

# Generate and immediately verify manifest SHA-256 hashes, shapes, finiteness, and split disjointness
PYTHONPATH=english python3 -m companion.chapter_18.data_pack --output /tmp/p04-data --verify
```

## 4. Expected Outputs & What Each Teaches

Running with `--output /tmp/p04-data --verify` produces `7` tracked files plus `manifest.json`:

- **Sub-pack outputs:**
  - `geometry/` (from `chapter_10.depth.experiment`): synthetic rectified stereo pair (`f = 120 px`, `B = 0.06 m`), reporting `valid_fraction = 0.69140625`, `median_disparity_px = 4.0`, `median_depth_m = 1.8`, `sigma_depth_m = 0.1125`, and `wrong_focal_depth_m = 1.98` (illustrating calibration-error sensitivity).
  - `video/` (from `chapter_12.video.experiment`): synthetic stabilization comparison (`raw_acceleration_rms = 2.937`, `causal` `desired_acceleration_rms = 0.424` with `0.0 ms` lookahead vs. `lookahead2` `0.549` with `66.7 ms` lookahead, both at `crop_fraction = 0.802`).
- **Paired SR split archives:**
  - `train.npz` (`20` scenes, seeds `100–119`), `validation.npz` (`5` scenes, seeds `200–204`), `test.npz` (`5` scenes, seeds `300–304`), each storing `scene_seeds`, `high`, and `low`.
- **Provenance manifest (`manifest.json`):**
  - `Data pack: 7 files; disjoint scenes`
  - `Verified: {"verified_files": 7, "disjoint_scenes": 30, "schema": "generated-imaging-v1"}`

## 5. Key Contract Checks & Pitfalls

1. **Synthetic truth is not device truth:** `manifest.json` explicitly tags outputs as `"procedural scene values and specified geometry/timestamps, not observed-device truth"`. Never present metrics computed on this pack as real-world sensor, safety, or XR comfort proof.
2. **Keep scenes intact across splits:** All patches, augmentations, and degradations derived from a single `scene_seed` must remain in the same split (`train`, `validation`, or `test`) to prevent data leakage and pseudoreplication.
3. **Track generator hashes alongside data hashes:** When upstream code (`sr.py`, `depth.py`, `video.py`, `registration.py`, `evaluation.py`) changes, `generator_sha256` changes even if array shapes stay identical—always regenerate and re-verify with `--verify` before comparing runs.
4. **Do not commit generated packs inside `english/data/captures/`:** Write outputs to a temporary or workspace build path such as `/tmp/p04-data`.
