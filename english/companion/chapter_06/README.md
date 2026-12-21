# Chapter 06 Companion Code & Lab L06

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_06/lab_l06_colab.ipynb)

**Lab L06: *Linear-Domain White-Balance Estimation and Counterexamples***

## 1. Purpose of Lab L06

Lab L06 establishes white balance as an **ill-posed physical inverse problem**—separating illuminant color from object reflectance under explicit masks, fixed processing stages, and failure contracts—validated on both the frozen `CH06-L06-V1` synthetic counterexamples and real 12-bit Android Camera2 `GBRG` RAW captures (captured on an Android 17 phone, API 37).

It verifies four core Chapter 6 concepts (Sections 6.1–6.6):

1. **Common Valid Mask, Gray-World & Neutral-ROI Baselines (Sections 6.2–6.3, Eq. 6-3):** On `16×24×3` linear scenes (`neutral_rich`, `red_wall`, `mixed`, `saturated`), show that Gray-World achieves `0.0°` on `neutral_rich` but fails by `25.871°` on `red_wall`, while Neutral-ROI recovers `0.0°` (`linear_mae = 0.0`).
2. **Fixed-Stage WB + CCM, Angular Error & Saturation (Sections 6.4–6.5, Eqs. 6-4 & 6-5):** Apply `z = M D x` keeping `linear_z` unclipped for MAE and sharing `encode_srgb` for display; compute angular error on inverse gains `1 / g` (never raw `g`); show `mixed` leaves equal-and-opposite `18.435°` errors under a single global gain; show `saturated` retains `linear_mae = 0.00958` even at `0.0°` illuminant angle.
3. **Log-Domain Temporal Smoothing & Occlusion Hold (Section 6.6, Eq. 6-6):** Hold previous log2 gains on occluded frames `9–11` (`HOLD_INVALID`), contrasting direct `β = 1.0` (`adapted_frame = 10`) vs. damped `β = 0.5` (`adapted_frame = 18`, max step `0.54977` vs. `1.09954`).
4. **Real-Device Black-Level Offset Trap & Cross-Sensor CCM (Sections 6.5.3 & 6.6, Worked Example 6-13):** On the committed Android 17 `ch06_a17_raw_thumb.npz` thumbnail (`black = 256`, `white = 4095`), show Neutral-Desk ROI tracks Camera2 Auto-AWB within **`2.31°`** when black-level subtraction is applied, vs. **`14.34°`** error when skipped.

## 2. File Map

| Path | Role |
| --- | --- |
| [`awb.py`](awb.py) | Core Chapter 6 primitives: `FIXED_CCM`, `CROSSTALK_MATRIX`, `valid_mask`, `estimate_gains` (Eq. 6-3, returns `NO_VALID_REGION` on empty masks), `angular_error_deg` (Eq. 6-5), `apply_wb_and_ccm` (Eq. 6-4), `smooth_awb_sequence` (Eq. 6-6), `make_synthetic_l06_scenes(crosstalk=...)`, and `experiment()` CLI. |
| [`color.py`](color.py) | Linear `3×3` CCM least-squares fitting (`fit_ccm`) and illuminant / encoded-domain transfer evaluation (`held_linear`, `mixed_unadapted`, `encoded_fit_applied_linear`). |
| [`run_lab_l06.py`](run_lab_l06.py) | Main Lab L06 runner: invokes `awb.experiment` + `color.experiment`, verifies `red_wall` and temporal-lag assertions, validates the real Android 17 RAW black-level offset trap (`2.31°` vs. `14.34°`), and provides `--demos` for WE 6-4/6-9, 6-5/6-8, 6-7, 6-10/6-11, 6-12, and crosstalk. |
| [`lab_l06_colab.ipynb`](lab_l06_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L06.1–L06.4, synthetic counterexamples, Worked Examples (`WE 6-4`–`6-12`), temporal occlusion hold, CCM fitting, the real Android 17 RAW black-level trap, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch06.py`](analyze_ch06.py) | Full 17-frame `.raw16` + `JPEG` analyzer generating `awb-sweep.csv`, `awb-estimators.csv`, `ch06_a17_raw_thumb.npz`, `ch06_summary.json`, `CH06_REPORT.md`, and Figures 6-2 / 6-3. |
| [`capture_ch06.py`](capture_ch06.py) | Route A live Android Camera2 capture script (`6A` auto/lock, `6B` presets, `6C` manual gains & `AUTO_OVERRIDE_TEST`, `6D` clipping). |
| [`../../data/captures/ch06_a17/`](../../data/captures/ch06_a17/) | Lightweight committed dataset (`ch06_a17_raw_thumb.npz`, `awb-sweep.csv`, `awb-estimators.csv`, `ch06_summary.json`, `CH06_REPORT.md`, `capabilities.json`, `capture_ledger.json`, `device_info.json`, `manifest_sha256.json`, `DRIVE_BACKUP.json`). |

## 3. How to Run Lab L06

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l06_colab.ipynb`](lab_l06_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_06/lab_l06_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch06_a17` thumbnail and synthetic counterexamples (CPU-only, no large download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The committed [`ch06_a17_raw_thumb.npz`](../../data/captures/ch06_a17/ch06_a17_raw_thumb.npz) thumbnail and CSVs let all synthetic and real-RAW checks run immediately:

```bash
# 1. Run the main Lab L06 runner (synthetic + CCM + real Android 17 RAW check)
PYTHONPATH=english python3 -m companion.chapter_06.run_lab_l06 --data english/data/captures/ch06_a17 --output /tmp/ch06-l06

# 2. Include reproducible Worked Example demos (WE 6-4/6-9, 6-5/6-8, 6-7, 6-10/6-11, 6-12) and crosstalk check
PYTHONPATH=english python3 -m companion.chapter_06.run_lab_l06 --data english/data/captures/ch06_a17 --output /tmp/ch06-l06 --demos

# 3. Run standalone module CLIs
PYTHONPATH=english python3 -m companion.chapter_06.awb --output /tmp/l06-awb
PYTHONPATH=english python3 -m companion.chapter_06.color --output /tmp/l06-color
```

### Option 2 — Full Route B (With 278.8 MB `.raw16` Archive from Google Drive)

To inspect all 17 full-resolution `RAW_SENSOR` + `JPEG` frames and regenerate CSVs, thumbnails, and figures:

1. Download `ch06_a17_dataset.tar.gz` (`278.8 MB`, `292338723` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1AlwlnOeR0bU8QKfZ3kFCQ9UTgRCgb7pT/view
   - Chapter folder: https://drive.google.com/drive/folders/14UHNsM5exOYDPMOva4LhSkoBzTs5jygh
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch06_a17_dataset.tar.gz
# Expected: 03718b5e9b1fd528a281ecb966dd6aaa3a988fd50e7f4c70719d65e219d14b2c
tar -xzf ~/Downloads/ch06_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_06.run_lab_l06 --data english/data/captures/ch06_a17 --output /tmp/ch06-l06
PYTHONPATH=english python3 -m companion.chapter_06.analyze_ch06 --data english/data/captures/ch06_a17 --figures english/figures-en/ch06
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect a Camera2 `FULL` or `LEVEL_3` Android phone via `adb` (with the shared capture APK built via `bash english/companion/common/build_apk.sh`):

```bash
PYTHONPATH=english python3 -m companion.chapter_06.capture_ch06 --serial <DEVICE_SERIAL> --install-apk --out english/data/captures/ch06_a17
PYTHONPATH=english python3 -m companion.chapter_06.analyze_ch06 --data english/data/captures/ch06_a17 --figures english/figures-en/ch06
```

## 4. Expected Results & What Each Number Teaches

### Synthetic `CH06-L06-V1` Counterexamples (`awb.json`)

| Scene | Method | Valid Px | Gains `(g_R, 1, g_B)` | Angle L / R (°) | Linear MAE | Clipped Px | OOB Vals |
| --- | --- | ---: | --- | :---: | ---: | ---: | ---: |
| `neutral_rich` | `unit` / `gray_world` / `neutral_roi` | `384 / 384 / 96` | `(1,1,1)` / `(0.625,1,1.4286)` / `(0.625,1,1.4286)` | `18.786` / `0.0` / `0.0` | `0.10125` / `0.0` / `0.0` | `0` | `96 / 0 / 0` |
| `red_wall` | `gray_world` | `384` | `(0.1662, 1.0, 1.4286)` | **`25.871 / 25.871`** | `0.16531` | `0` | `0` |
| `red_wall` | `neutral_roi` | `16` | `(0.625, 1.0, 1.4286)` | **`0.0 / 0.0`** | `0.0` | `0` | `0` |
| `mixed` | `gray_world` / `neutral_roi` | `384 / 96` | `(0.8696, 1.0, 0.8696)` | `18.435 / 18.435` | `0.08755` | `0` | `0` |
| `saturated` | `gray_world` / `neutral_roi` | `288 / 96` | `(0.875,1,1.4286)` / `(0.5,1,1.4286)` | `15.488` / **`0.0`** | `0.06948` / **`0.00958`** | `96` | `0` |

### Temporal Occlusion Hold (`Eq. 6-6`), CCM Fit (`color.py`) & Real Android 17 RAW

- **Temporal hold (frames 9–11 occluded, step at F8):** `beta = 1.0` adapts at **`F10`** (`2` frames, max log2 step `1.09954`); `beta = 0.5` adapts at **`F18`** (`10` frames, max log2 step `0.54977`).
- **Linear `3×3` CCM fit (`color.py`):** `held_linear` RMSE = `1.99e-16`; `mixed_unadapted` RMSE = `0.1387`; `encoded_fit_applied_linear` RMSE = `0.00828`.
- **Real Android 17 12-bit RAW thumbnail (`run_lab_l06.py`):** Neutral-Desk ROI (`BL = 256`) differs from Camera2 Auto-AWB by **`2.31°`**, while skipping black subtraction (`BL = 0`) inflates the difference to **`14.34°`**. (Full-res `analyze_ch06.py` reports `2.3°` vs. `14.4°`, green-channel invariance `CV = 0.150%` across 15 AWB/manual states, and cross-sensor CCM transfer `RMSE = 0.2629`.)

### Optional `--demos` Highlights

- **WE 6-4 / 6-9:** `1 px` vs. `100 px` red wall gives identical biased gains `(0.15625, 1.0, 1.42857)`.
- **WE 6-5 / 6-8:** Gains `(2.0, 1.0, 1.6)` → WB `(0.2, 0.2, 0.08)` → CCM `z = (0.2, 0.206, 0.068)`.
- **WE 6-7:** Clean neutral gains `(0.5, 1.0, 2.0)` vs. `+0.05` residual offset `(0.6, 1.0, 1.5)`.
- **WE 6-10 / 6-11:** Mixed cards yield global `g = (0.8696, 1.0, 0.8696)` → `L=(0.417, 0.3, 0.183)`, `R=(0.183, 0.3, 0.417)`; clipped `R = 1.2 → 1.0` multiplied by exact `0.5` yields `0.5` (`< 0.6`).
- **WE 6-12:** `angle(1/g, e) = 0.000°` vs. wrong `angle(g, e) = 35.26°`.
- **Crosstalk & empty mask:** `make_synthetic_l06_scenes(crosstalk=True)` shifts `neutral_roi` to `angle = 1.89°`, `linear_mae = 0.01370`; an empty mask returns `status = "NO_VALID_REGION"`, `gains = None`.

## 5. Key Contract Checks & Pitfalls

1. **Always subtract black level before AWB statistics:** On the Android 17 RAW thumbnail, forgetting `BL = 256` collapses blue gain and turns `2.31°` agreement into `14.34°` error.
2. **Never feed raw gains into `angular_error_deg`:** Pass `est_illum = 1 / g` (not `g`), or a perfect gain reads `35.26°` error (WE 6-12).
3. **Preserve `NO_VALID_REGION` when a mask is empty:** Never silently substitute unit gains or zero error when no valid pixels exist.
4. **Never drop saturated pixels from color MAE evaluation:** Keep all pixels in the evaluation region so `saturated` retains its `0.00958` clipping loss even at `0.0°` illuminant error.
