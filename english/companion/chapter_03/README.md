# Chapter 03 Companion Code & Lab L03

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_03/lab_l03_colab.ipynb)

**Lab L03: *Minimal ISP and Stage-by-Stage Error Diagnosis on Real RAW***

## 1. Purpose of Lab L03

Lab L03 turns Chapter 2's RAW input contract into a **transparent, stage-inspectable 5-stage Python ISP** executed on real multi-stream Android Camera2 captures (`RAW_SENSOR` + `DNG` + `JPEG` + `YUV_420_888`, captured on an Android 17 phone, API 37). Instead of guessing from a final JPEG, every intermediate array is preserved so errors can be localized to their exact entry stage.

It validates four core Chapter 3 concepts:

1. **Unclipped 5-Stage Minimal ISP & Separate Masks (Sections 3.1–3.5, Lab L03.2):** Implements `normalized_mosaic -> camera_rgb -> balanced_rgb -> linear_output_rgb -> display_rgb` with **no intermediate clipping** before `encode_srgb`. Sensor RAW saturation (`raw_valid`) is tracked separately from negative (`< 0`) or over-range (`> 1`) values produced by white-balance gains and the `3×3` CCM.
2. **Single-Setting Fault Localization Staircase (Section 3.6.2, Lab L03.3 Step 3):** Injects four isolated faults—`wrong_black_512`, `wrong_phase_GRBG`, `skip_wb_ccm`, and `skip_srgb_gamma`—confirming an exact `0.00000` MAE prefix before each fault's entry stage (Stages 1, 2, 3, and 5 respectively) and verifying exact restoration (`MAE = 0.0`).
3. **Bilinear Normalized-Convolution Demosaicing & sRGB Contract Checks (Sections 3.3.5 & 3.5.3, Lab L03.5):** Verifies exact constant-RGB recovery (`max error < 1e-12`) across all four CFA phases (`RGGB`, `BGGR`, `GRBG`, `GBRG`), preserved observed Bayer sites, and piecewise sRGB continuity at the `0.0031308` linear-to-gamma knee.
4. **Hardware ISP `NR × Edge` Ablation & Over-Range Audit (Section 3.6.5, Lab L03.3 Step 4):** Examines real Camera2 `NOISE_REDUCTION_MODE × EDGE_MODE` ablations (`nr=0/2, edge=0/2` at locked `14.99 ms / ISO 200 / WB / CCM`)—illustrating hardware edge-threshold coring versus textbook linear unsharp masking—and separates sensor RAW saturation (`= 4095`) from linear WB/CCM over-range (`> 1.0`) and negative CCM values (`< 0.0`).

## 2. File Map

| Path | Role |
| --- | --- |
| `isp.py` | Core student functions: `demosaic(mosaic, pattern)` (bilinear normalized-convolution borders), `encode_srgb(linear)` (piecewise IEC 61966-2-1 OETF), and `process(...)` (5-stage ISP returning all stage arrays + `raw_valid`). Reuses `normalize` from `../chapter_02/sensor.py`. |
| `run_lab_l03.py` | Main Lab L03 diagnostic harness: runs the baseline ISP on `ch03_raw_crop_256.npz`, prints stage stats, runs all 4 single-setting fault ablations, verifies exact restoration (`MAE = 0.0`), checks all 4 CFA phases + sRGB knee continuity and the one-column shifted crop (`GBRG -> BGGR`, unequal 2×2 black), and prints the Step 4 hardware NR × Edge table and the 20 ms vs. 60 ms over-range audit. |
| `lab_l03_colab.ipynb` | Step-by-step interactive Google Colab / Jupyter notebook running the 5-stage ISP on `ch03_raw_crop_256.npz`, fault-localization staircase heatmap, WB/CCM over-range audit, hardware NR × Edge coring demo, and Guiding Questions (`Q1`–`Q4`). |
| `capture_ch03.py` | Route A live Android Camera2 multi-stream capture script (7 frames: `RAW_SENSOR`, `DNG`, `JPEG`, `YUV_420_888`). |
| `analyze_ch03.py` | Full multi-stream analyzer generating `ch03_raw_crop_256.npz`, `isp-fault-ablation.csv`, `hw-isp-ablation.csv`, `ch03_summary.json`, `CH03_REPORT.md`, and verification plots. |
| `../../data/captures/ch03_a17/` | Lightweight committed dataset (`ch03_raw_crop_256.npz`, `isp-fault-ablation.csv`, `hw-isp-ablation.csv`, `ch03_summary.json`, `CH03_REPORT.md`, `capabilities.json`, `capture_ledger.json`, `DRIVE_BACKUP.json`, and plots). |

## 3. How to Run Lab L03

Run commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l03_colab.ipynb`](lab_l03_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_03/lab_l03_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `256×256` `ch03_a17` RAW crop (CPU-only, no 265 MB archive download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The frozen `256×256` real Bayer crop ([`ch03_raw_crop_256.npz`](../../data/captures/ch03_a17/ch03_raw_crop_256.npz)) and ablation tables ([`isp-fault-ablation.csv`](../../data/captures/ch03_a17/isp-fault-ablation.csv), [`hw-isp-ablation.csv`](../../data/captures/ch03_a17/hw-isp-ablation.csv)) are already included in this repository:

```bash
# 1. Run the Lab L03 stage-by-stage diagnostic & fault-localization harness
python3 english/companion/chapter_03/run_lab_l03.py --data-dir english/data/captures/ch03_a17

# 2. Run the standalone ISP module self-checks (synthetic BGGR + real A17 crop PNGs)
PYTHONPATH=english python3 -m companion.chapter_03.isp --output /tmp/ch03-isp
```

### Option 2 — Full Route B (With Full Multi-Stream Archive from Google Drive)

To inspect the full `4080×3064` `.raw16`/`.dng`/`.jpg` and `1280×720` `.yuv` frames and regenerate plots with `analyze_ch03.py`:

1. Download `ch03_a17_dataset.tar.gz` (`265 MB`) from Google Drive:
   - Archive: https://drive.google.com/file/d/1lJZ_HtonFdNG8LbQiv_3QyhI-SE0975o/view
   - Chapter folder: https://drive.google.com/drive/folders/1OlbfDwMdv0XwVZIZoncQ0QHjA0dj2x1S
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch03_a17_dataset.tar.gz
# Expected: 0adb99b3d11aba86ccc349c8724f9d304432975da5d10c14b8d520f6d793e754
tar -xzf ~/Downloads/ch03_a17_dataset.tar.gz -C english/data/captures/
python3 english/companion/chapter_03/run_lab_l03.py --data-dir english/data/captures/ch03_a17
python3 english/companion/chapter_03/analyze_ch03.py
```

### Option 3 — Live Capture Route A (Own RAW-Capable Android Phone via `adb`)

Requires an Android phone with Camera2 `RAW_SENSOR` support facing a static high-contrast test target under steady lighting:

```bash
bash english/companion/common/build_apk.sh
adb -s <DEVICE_SERIAL> install -r -g english/companion/common/build/book-camcapture.apk
python3 english/companion/chapter_03/capture_ch03.py --serial <DEVICE_SERIAL> --out english/data/captures/ch03_mydevice
python3 english/companion/chapter_03/analyze_ch03.py --data-dir english/data/captures/ch03_mydevice
python3 english/companion/chapter_03/run_lab_l03.py --data-dir english/data/captures/ch03_mydevice
```

Always capture into a new folder: `capture_ch03.py` and `analyze_ch03.py` default to `ch03_a17` and would overwrite the archived book dataset. For any folder other than `ch03_a17`, `analyze_ch03.py` writes its figures into that folder instead of `english/figures-en/ch03/` (override with `--fig-dir`). Your phone gives numbers different from the `ch03_a17` values below.

## 4. Expected Key Results (`ch03_a17`)

Running `run_lab_l03.py --data-dir english/data/captures/ch03_a17` (`256×256` `GBRG`, `black = 256.0`, `white = 4095.0`, `WB = [1.9408, 1.0, 1.9572]`) produces:

- **Baseline Stage Ranges:**
  - `normalized_mosaic`: shape `(256, 256)`, mean `+0.18705`
  - `camera_rgb`: shape `(256, 256, 3)`, mean `+0.16700`
  - `balanced_rgb`: shape `(256, 256, 3)`, mean `+0.24733`
  - `linear_output_rgb`: shape `(256, 256, 3)`, min `-0.02408`, mean `+0.24748`, max `+0.46627`
  - `display_rgb`: shape `(256, 256, 3)`, mean `+0.49608`
  - `RAW saturated frac: 0.000% | CCM < 0 frac: 2.534% | CCM > 1 frac: 0.000%`
- **Single-Setting Fault Ablation Staircase (MAE vs. Baseline):**

  | Fault Condition | First Difference Stage | `normalized_mosaic` | `camera_rgb` | `balanced_rgb` | `linear_output_rgb` | `display_rgb` |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | `wrong_black_512` | `normalized_mosaic` | `0.05808` | `0.05952` | `0.09898` | `0.11893` | `0.14441` |
  | `wrong_phase_GRBG` | `camera_rgb` | `0.00000` | `0.01256` | `0.02447` | `0.05840` | `0.09528` |
  | `skip_wb_ccm` | `balanced_rgb` | `0.00000` | `0.00000` | `0.08033` | `0.08628` | `0.10284` |
  | `skip_srgb_gamma` | `display_rgb` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.24849` |

- **Checks:** Restoration (`MAE = 0.0`): `PASSED`; all 4 CFA phases exact on constant RGB + sRGB knee continuity: `PASSED`; one-column shifted crop (`GBRG -> BGGR`, black `[258, 250, 262, 254]`): `PASSED`.
- **Hardware ISP & Over-Range (Step 4, printed from `hw-isp-ablation.csv` and `ch03_summary.json`; details in [`CH03_REPORT.md`](../../data/captures/ch03_a17/CH03_REPORT.md)):**
  - `NR=HQ, Edge=OFF` reduces flat-patch noise `31%` (`2.75 -> 1.89 DN`) while preserving edge gradient (`62.02 DN/px`).
  - `NR=OFF, Edge=HQ` boosts edge slope `+19.6%` (`63.09 -> 75.43 DN/px`) and overshoot `2.43×` (`1.07 -> 2.60 DN`) without raising flat noise (`2.40 DN`, edge-threshold coring).
  - At `59.99 ms / ISO 200`, `25.65%` of pixels saturate in RAW while `51.47%` exceed `1.0` after WB/CCM (`25.82%` RAW-valid yet over-range).
