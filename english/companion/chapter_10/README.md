# Chapter 10 Companion Code & Lab L10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_10/lab_l10_colab.ipynb)

**Lab L10: *Known Calibration, Disparity, and Depth***

## 1. Purpose of Lab L10

Lab L10 verifies the rectified multi-camera geometry chain—units, intrinsics under crop/scale, disparity sign convention, ambiguity & left–right rejection, metric triangulation `Z = fB/d`, uncertainty growth with `Z²`, and focal-length error propagation—on both synthetic stereo pairs and real simultaneous dual-physical Android Camera2 captures (captured on an Android 17 phone, API 37).

It tests four core Chapter 10 concepts (Sections 10.1–10.6 & 10.8):

1. **Projection Units & Crop/Scale Intrinsics (Section 10.2, WE 10-2 & 10-3):** Mixing `mm` with `m` breaks homogeneous projection (`40,320 px` instead of `360 px`), and HAL scaler cropping shifts magnification from the active-array ratio (`2.01×`) to `1.18×` on real `ch10_a17` Wide+Ultrawide streams.
2. **Rectified Matching Sign, Ambiguity & L/R Consistency (Section 10.3, WE 10-4 & 10-5):** Forward (`source` at `x − d`) and reverse (`x + d_R`) passes must use opposite signs; matches must pass SAD `< 0.04`, runner-up gap `> 0.01`, and `|d_L(x) − d_R(x − d_L)| ≤ 0.5 px`.
3. **Metric Triangulation, Invalid Preservation & `Z²` Error (Section 10.4, Eq. 10-5, WE 10-6..10-9):** Non-positive/invalid disparities stay `NaN`/`False` (never finite distant depths); exact `±1 px` errors are asymmetric (`+0.087 / −0.080 m` at `d = 24`) and blow up at long range (`d = 8 → −0.667 m`). Accuracy must always be reported alongside coverage.
4. **Focal-Length Propagation, Sync Skew & Color Seams (Sections 10.1.3, 10.5 & 10.6, WE 10-1, 10-11, 10-12):** Perturbing conversion `f` by `+3%` / `+10%` scales all depths proportionally (`1.80 → 1.98 m` in `depth.py`). Simultaneous `ch10_a17` captures quantify real `APPROXIMATE` timestamp skew and Wide+Tele color/FoV seams.

## 2. File Map

| Path | Role |
| --- | --- |
| [`depth.py`](depth.py) | Core T11 stereo module: `match()` (`3×3` SAD, `< 0.04` cost, `> 0.01` margin), `stereo()` (L/R consistency `≤ 0.5 px`), `depth_from_disparity()` (`Z = fB/d`, `σ_Z = (fB/d²)σ_d`, explicit `NaN` masking), and `experiment()` (`24×32`, `f = 120 px`, `B = 0.06 m`, `+10%` focal check). |
| [`run_lab_l10.py`](run_lab_l10.py) | Main Lab L10 offline harness: WE 10-2/10-3/10-6..10-8/10-12 & component assertions, `depth.experiment()`, real `ch10_a17_rectified_pair.npz` depth-ordering & flat-desk rejection check, and `--demos` for WE 10-2..10-12. |
| [`lab_l10_colab.ipynb`](lab_l10_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L10.1–L10.8, projection/intrinsics checks, T11 stereo, `Z = fB/d` uncertainty, real Wide+UW depth maps, sync/color-seam audits, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch10.py`](analyze_ch10.py) | Full real multi-camera analyzer generating `ch10-sync-skew.csv`, `ch10-stereo-regions.csv`, `ch10_a17_rectified_pair.npz`, `ch10_summary.json`, `CH10_REPORT.md`, and Figures 10-9/10-10. |
| [`capture_ch10.py`](capture_ch10.py) | Route A live Android Camera2 simultaneous dual-physical capture script (`10A` Wide+UW, `10B` Wide+Tele via `Ch10MultiCamRunner`). |
| [`../../data/captures/ch10_a17/`](../../data/captures/ch10_a17/) | Committed lightweight dataset (`ch10_a17_rectified_pair.npz`, `ch10-stereo-regions.csv`, `ch10-sync-skew.csv`, `ch10_multicam.json`, `ch10_summary.json`, `CH10_REPORT.md`, `DRIVE_BACKUP.json`, `capabilities.json`). |

*Note:* `depth.py` and `run_lab_l10.py` reuse `remap` from `companion.chapter_08.registration`, `Ch10MultiCamRunner.java` lives under `../common/android_app/src/com/book/camcapture/`, and `data_pack.py` lives under `../chapter_18/`. In `ch10_a17_rectified_pair.npz`, `left_rot_256` and `right_rot_256` are stored rotated 90° CCW to `(256, 192)` so the vertical baseline becomes horizontal during matching.

## 3. How to Run Lab L10

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l10_colab.ipynb`](lab_l10_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_10/lab_l10_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the real `ch10_a17` rectified pair and calibration tables (CPU-only, zero extra installs, no archive download required).

### Option 1 — Instant Offline Run (No Large Download Needed)

The compact rectified Wide+Ultrawide pair ([`ch10_a17_rectified_pair.npz`](../../data/captures/ch10_a17/ch10_a17_rectified_pair.npz)) and calibration/skew tables are already committed:

```bash
# 1. Run the main Lab L10 verification harness
PYTHONPATH=english python3 -m companion.chapter_10.run_lab_l10 --data english/data/captures/ch10_a17 --output /tmp/ch10-l10

# 2. Include reproducible Worked Example demos (WE 10-2..10-8, 10-11, 10-12)
PYTHONPATH=english python3 -m companion.chapter_10.run_lab_l10 --data english/data/captures/ch10_a17 --output /tmp/ch10-l10 --demos

# 3. Run standalone T11 synthetic stereo & focal-perturbation check
PYTHONPATH=english python3 -m companion.chapter_10.depth --output /tmp/ch10-depth
```

### Option 2 — Full Route B (With 11.5 MB Archive from Google Drive)

1. Download `ch10_a17_dataset.tar.gz` (`11.5 MB`, `12,011,249` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1p2C0zuvu4Vg0daBDMjPiZ69fwm6zsGu6/view
   - Chapter folder: https://drive.google.com/drive/folders/1yjg6TexThE2URbiM5e8nx25bl9QuT2lW
2. Verify SHA-256, extract, and regenerate all CSVs, reports, and figures:

```bash
shasum -a 256 ~/Downloads/ch10_a17_dataset.tar.gz
# Expected: ac049539247a80050ce269582c763e777f77792f393d088f1506dc6f2a7d83da
tar -xzf ~/Downloads/ch10_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_10.analyze_ch10 --data english/data/captures/ch10_a17 --figures english/figures-en/ch10
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect a multi-camera Android phone supporting simultaneous physical Camera2 streams via `adb` and capture into a new directory:

```bash
PYTHONPATH=english python3 -m companion.chapter_10.capture_ch10 --serial <DEVICE_SERIAL> --out english/data/captures/ch10_live --install-apk
PYTHONPATH=english python3 -m companion.chapter_10.analyze_ch10 --data english/data/captures/ch10_live --figures english/figures-en/ch10
```

## 4. Expected Results & What Each Number Teaches

### Synthetic T11 Baseline (`depth.py`, `24×32`, `f = 120 px`, `B = 0.06 m`, `σ_d = 0.25 px`)

| Metric | Value | Meaning |
| --- | ---: | --- |
| `valid_fraction` | `0.6914` | Border + `6×4` flat patch + occluded edge pixels are rejected. |
| `median_disparity_px` | `4.0 px` | Matches injected shift `remap(left, +4, 0)`. |
| `median_depth_m` | `1.800 m` | Exact `120 × 0.06 / 4`. |
| `sigma_depth_m` | `0.1125 m` | First-order `(120 × 0.06 / 4²) × 0.25`. |
| `wrong_focal_depth_m` (`f = 132`) | `1.980 m` | `+10%` conversion focal error scales depth exactly `1.10×`. |

### Real Android 17 Phone Multi-Camera Results (`ch10_a17`, `CH10_REPORT.md`)

- **Logical `0` (`sensorSyncType = APPROXIMATE`):** Physical `2` Wide (`6.90 mm`, `f = 2837.45 px`, origin), `3` Ultrawide (`2.02 mm`, `f = 1410.63 px`, `B = 16.81 mm`), `4` Telephoto (`19.52 mm`, `f = 12356.70 px`, `B = 30.69 mm`). Active-array ratio `f2/f3 = 2.01×`, while HAL-cropped `1×` streams yield `1.18×`.
- **Timestamp skew:** Simultaneous `10A` Wide+UW skews **`−0.64` to `−6.11 ms`**; `10B` Wide+Tele reaches **`+11.99` / `+12.50 ms`** during AE convergence and **`−0.84 ms`** once settled.
- **Rectified `256×192` sparse `depth.py` regions (`f = 178.04 px`, `fB = 2.993 px·m`, `5.8%` overall valid):**

| Region | Valid (%) | Median `d` (px) | Median `Z` (m) | `σ_Z` at `0.5 px` (m) | `Z` at `+3% f` (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near MIT Bottle | `4.80` | `13` | `0.230` | `0.009` | `0.237` |
| Near Notebook | `13.37` | `15` | `0.200` | `0.007` | `0.206` |
| Mid Chart & Wall | `7.72` | `8` | `0.374` | `0.023` | `0.385` |
| Far Left Office | `6.73` | `1` | `2.993` | **`1.497`** | `3.083` |
| Flat White Desk | **`1.48`** | `18` | `0.166` | `0.005` | `0.171` |

- **Wide+Tele FoV & color seam:** Telephoto covers **`23.0%`** linear (`5.3%` area) of Wide; matching gray fabric reads Wide `[0.523, 0.511, 0.499]` vs. Tele `[0.591, 0.564, 0.530]` (`ΔRGB = [+0.068, +0.053, +0.031]`).

### Optional `--demos` Highlights

- **Demo A (WE 10-2, 10-3):** `(0.1, 0, 2) m → u = 360 px` vs. mm-bug `40,320 px` (`63.0×` width); crop `20 px` + half-scale → `f' = 400, c_x' = 150`.
- **Demo B (WE 10-4, 10-5):** Forward and reverse `match()` recover `d = 6`, wrong sign returns `0` valid, flat patch returns `0` valid; cost gap `0.001 < 0.01` rejected.
- **Demo C (WE 10-6..10-8, `fB = 48`):** `d = 24 → 2.00 m` (`d = 23: +0.086957 m`, `d = 25: −0.080000 m`, lin `±0.083333 m`); `d = 8 → 6.00 m` (`d = 9: −0.666667 m`, lin `−0.75 m`).
- **Demo D (WE 10-11, 10-12):** Aligned gray avg `(0.44, 0.40, 0.38)`; `f × 1.03` scales `[2.0, 6.0] m` to `[2.06, 6.18] m`.

## 5. Key Contract Checks & Pitfalls

1. **Keep `depth.py` and `CH10-L10-V1` configs separate:** `depth.py` uses `24×32` scalar images, `f = 120 px`, `d ∈ 0..6`, cost `< 0.04`, gap `> 0.01`, L/R `≤ 0.5 px`; `CH10-L10-V1` uses `24×40` RGB, `f = 80 px`, `d ∈ 1..8`, L/R `≤ 1 px`.
2. **Keep non-positive/invalid disparities as `NaN`/`False`:** Never replace `d ≤ 0` with a small epsilon that turns failures into distant finite depths.
3. **Never trust `d = 1` first-order uncertainty literally:** At `d = 1 ± 0.5 px`, linear `±1.50 m` misses the asymmetric exact interval (`~2.0` to `~6.0 m`).
4. **Update `K` for HAL crops before stereo:** Reusing uncropped active-array intrinsics on cropped Logical-0 streams breaks metric scale immediately.
