# Chapter 02 Companion Code & Lab L02

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_02/lab_l02_colab.ipynb)

**Lab L02: *From Real RAW Code Values to a Photon Transfer Curve***

## 1. Purpose of Lab L02

Lab L02 teaches how to turn raw integer pixels from an Android camera sensor into **physical noise and dynamic-range measurements**—without needing a proprietary vendor datasheet.

It validates four core Chapter 2 concepts directly on real 12-bit Android Camera2 `RAW_SENSOR` captures (captured on an Android 17 phone, API 37):

1. **RAW Contract & Unbiased Normalization (Section 2.4, Eq. 2-8):** Raw code values only represent light intensity after subtracting the per-phase black level `b` and dividing by the usable span `W = w - b` (`256` and `4095`, so `W = 3839 DN` on this device)—while **keeping negative below-black values unclipped** so averages are not biased upward (on the near-dark `002` frame, clipping negatives first raises the mean by about 13%).
2. **Photon Transfer Curve & Nonnegative Noise Fitting (Section 2.5.2, Eqs. 2-11 & 2-12):** Using temporal frame pairs (half the variance of `I1 - I2` cancels static spatial nonuniformity), plotting temporal variance against black-subtracted mean fits the straight line `Var(v) = K * m + K^2 * sigma_r^2` to recover:
   - Total conversion gain `K` (`DN/e⁻`),
   - Read noise `sigma_r` (in `DN` and input-referred electrons `e⁻`),
   - Camera2 normalized noise parameters `S = K / W` and `O = (K * sigma_r / W)^2` (cross-checked against the device's `SENSOR_NOISE_PROFILE`).
3. **Gain Scaling & Model Failure / Clipping Bias (Sections 2.5.3 & 2.5.6):** Raising sensitivity `4×` from ISO 100 to ISO 400 steepens `K` by `~4×` while reducing highlight headroom by `4×`; leaving saturated patches in the fit collapses temporal variance near `4095 DN`, cutting estimated `K` in half and inflating RMSE by `12–16×`.
4. **Same-Brightness SNR Drop & Fixed-Pattern Noise Floor (Sections 2.5.5 & 2.6.1):** Equal-EV shots (`ISO 100 / 40 ms`, `ISO 400 / 10 ms`, `ISO 1600 / 2.5 ms`) look equally bright while SNR drops `~6 dB` per `4×` ISO step; averaging `N = 1..8` frames reduces random temporal variance as `1/N` but cannot remove the constant spatial FPN floor (`~995 DN²`).

## 2. File Map

| Path | Role |
| --- | --- |
| `sensor.py` | Core student functions: `normalize(codes, black, white)` (2×2 Bayer black subtraction, unclipped negatives, saturation mask) and `fit_noise(mean, variance)` (constrained nonnegative least-squares PTC fit). |
| `run_lab_l02.py` | Main Lab L02 evaluation harness: Part A (dark / normal / clipped frame normalization from `.raw16`, or from `frame-statistics.csv` offline), Part B (ISO 100/400 clean PTC fits, measured vs. HAL `SENSOR_NOISE_PROFILE` `(S, O)`, clipping-bias ablation, leave-one-out range, and `1 / Var²` weighted fit), Part C (same-brightness SNR triad and `N = 1, 2, 4, 8` FPN floor from `ch02_summary.json`), and L02.4 contract checks including the one-column shifted crop. `--demos` adds optional aliasing and binning demos. |
| `lab_l02_colab.ipynb` | Step-by-step interactive Google Colab / Jupyter notebook walking through L02.1–L02.6, Eq. (2-8) normalization, ISO 100/400 PTC vs. HAL fits, clipping bias, equal-EV SNR triad, FPN floor plots, and Guiding Questions (`Q1`–`Q4`). |
| `raw_data.py` | Reference 16-bit uncompressed CFA TIFF/DNG decoder and metadata validator (for studying Section 2.4.3 storage layout and DNG tags; not invoked by `run_lab_l02.py`). |
| `capture_ch02.py` | Route A live Android Camera2 capture script (requires the shared capture APK). |
| `analyze_ch02.py` | Full 33-frame `.raw16` analyzer generating `temporal-pairs.csv`, `frame-statistics.csv`, `ch02_summary.json`, `CH02_REPORT.md`, and verification figures. |
| `../../data/captures/ch02_a17/` | Lightweight committed dataset (`temporal-pairs.csv`, `frame-statistics.csv`, `ch02_summary.json`, `CH02_REPORT.md`, `capabilities.json`, `capture_ledger.json`, and plots; the full archive's SHA-256 is printed in Section L02.1). |

## 3. How to Run Lab L02

Run commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l02_colab.ipynb`](lab_l02_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_02/lab_l02_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch02_a17` measurements (CPU-only, no 574 MB `.raw16` download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The measured pair table ([`temporal-pairs.csv`](../../data/captures/ch02_a17/temporal-pairs.csv)) and summaries ([`ch02_summary.json`](../../data/captures/ch02_a17/ch02_summary.json), [`CH02_REPORT.md`](../../data/captures/ch02_a17/CH02_REPORT.md)) are already included in this repository:

```bash
# 1. Run the Lab L02 evaluation harness (default --phase 0 = Gb; pass 0..3 for Gb/B/R/Gr)
python3 english/companion/chapter_02/run_lab_l02.py --data-dir english/data/captures/ch02_a17

# 2. Include optional demos (Worked Examples 2-4 aliasing & 2-6 binning)
python3 english/companion/chapter_02/run_lab_l02.py --data-dir english/data/captures/ch02_a17 --demos

# 3. Run the standalone sensor module self-checks across all 4 Bayer phases
PYTHONPATH=english python3 -m companion.chapter_02.sensor --output /tmp/ch02-sensor
```

### Option 2 — Full Route B (With Pixel-Level `.raw16` Frames from Google Drive)

To also run **Part A** on the full `4080×3064` `.raw16` frames and regenerate the verification figures with `analyze_ch02.py`:

1. Download `ch02_a17_dataset.tar.gz` (`574 MB`) from Google Drive:
   - Archive: https://drive.google.com/file/d/1Z9jUhPAOO__c6xLojPBE937lDV2nluW4/view
   - Chapter folder: https://drive.google.com/drive/folders/1YPYGoAM_I2UE_sb-fslUjiK2MhoxOzvN
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch02_a17_dataset.tar.gz
# Expected: d62d80b164e4ecb04e368718b0102ae0f566131020d8c94780188021f0b1e3d6
tar -xzf ~/Downloads/ch02_a17_dataset.tar.gz -C english/data/captures/
python3 english/companion/chapter_02/run_lab_l02.py --data-dir english/data/captures/ch02_a17
python3 english/companion/chapter_02/analyze_ch02.py
```

### Option 3 — Live Capture Route A (Own RAW-Capable Android Phone via `adb`)

Requires an Android phone with Camera2 `FULL` or `LEVEL_3` (`RAW_SENSOR` + `MANUAL_SENSOR`) support aimed at a static test target under steady lighting:

```bash
bash english/companion/common/build_apk.sh
adb -s <DEVICE_SERIAL> install -r -g english/companion/common/build/book-camcapture.apk
python3 english/companion/chapter_02/capture_ch02.py --serial <DEVICE_SERIAL> --out english/data/captures/ch02_mydevice
python3 english/companion/chapter_02/analyze_ch02.py --data-dir english/data/captures/ch02_mydevice
python3 english/companion/chapter_02/run_lab_l02.py --data-dir english/data/captures/ch02_mydevice
```

Always capture into a new folder: `capture_ch02.py` and `analyze_ch02.py` default to `ch02_a17` and would overwrite the archived book dataset. For any folder other than `ch02_a17`, `analyze_ch02.py` writes its figures into that folder instead of `english/figures-en/ch02/` (override with `--fig-dir`). Your phone gives numbers different from the `ch02_a17` values below.

## 4. Expected Key Results (`Gb` Phase, `ch02_a17`)

When running `run_lab_l02.py --data-dir english/data/captures/ch02_a17`, expected outputs are:

- **ISO 100 (31 clean ROIs, 36 total):**
  - Clean unweighted fit: `K = 0.29062 DN/e-`, `var_r = 5.8033 DN^2` (`sigma_r = 2.409 DN = 8.29 e-`), `RMSE = 14.281 DN^2`
  - Normalized (Eq. 2-12): `S = 7.5703e-05`, `O = 3.9377e-07`
  - With clipped points included: `K = 0.12716 DN/e-`, `RMSE = 232.34 DN^2`
  - Grad weighted fit (`1 / Var²`): `K = 0.29278 DN/e-`, `var_r = 0.6249 DN^2`
  - HAL `SENSOR_NOISE_PROFILE`: `S = 8.1930e-05`, `O = 1.9895e-08` (measured/HAL: `S x0.924`, `O x19.8`)
- **ISO 400 (31 clean ROIs, 36 total):**
  - Clean unweighted fit: `K = 1.15871 DN/e-` (`3.99×` ISO 100), `var_r = 53.0855 DN^2` (`sigma_r = 7.286 DN = 6.29 e-`), `RMSE = 85.963 DN^2`
  - Normalized (Eq. 2-12): `S = 3.0183e-04`, `O = 3.6020e-06`
  - With clipped points included: `K = 0.40916 DN/e-`, `RMSE = 1019.50 DN^2`
  - Grad weighted fit (`1 / Var²`): `K = 1.19786 DN/e-`, `var_r = 2.7226 DN^2`
  - HAL `SENSOR_NOISE_PROFILE`: `S = 3.1706e-04`, `O = 2.1049e-07` (measured/HAL: `S x0.952`, `O x17.1`)
- **Part A (Step 1):** dark `002` signed norm mean `+0.00020` (9.608% below black), normal `008_40ms` `+0.23316`, clipped `012_120ms_clip` `+0.60756` (23.656% saturated). With the `.raw16` frames it also prints per-phase means (dark `Gb=+0.00028 B=+0.00012 R=+0.00013 Gr=+0.00028`) and the clip-0 mean (`+0.00023` for the dark frame, 13% higher).
- **Part C (Step 4):** SNR `39.29 / 32.98 / 26.05 dB` for ISO 100 / 400 / 1600 at equal brightness (`-6.3` and `-13.2 dB`); FPN floor `≈ 995.3 DN^2` (`sigma_FPN ≈ 31.5 DN`) across `N = 1, 2, 4, 8`.
- **Contract Check (L02.4):**
  - `Unfamiliar black [63,65,64,66] / white 511 / negative & clipped mask: PASSED`
  - `One-column shifted crop with re-declared black [65,63,66,64] equals the unshifted slice; reusing [63,65,64,66] on the shifted crop does not: PASSED`

For full device context, see [`CH02_REPORT.md`](../../data/captures/ch02_a17/CH02_REPORT.md).
