# Chapter 09 Companion Code & Lab L09

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_09/lab_l09_colab.ipynb)

**Lab L09: *Benefits and Failure Conditions of Multi-Frame Averaging***

## 1. Purpose of Lab L09

Lab L09 tests the equal-exposure burst averaging model on both synthetic ground-truth bursts and real 12-bit Android Camera2 low-light `RAW_SENSOR` captures (captured on an Android 17 phone, API 37).

It verifies four core Chapter 9 concepts (Sections 9.1–9.6 & 9.8):

1. **Unclipped Linear Averaging & `1/N` Scaling (Sections 9.1.1 & 9.3, Eqs. 9-2..9-4, WE 9-4..9-6):** Retain negative black-level-subtracted noise during estimation (early clipping to `≥ 0` biases the dark-navy red channel `+2.61%`), verify `σ²/N` variance scaling across `N = 1, 4, 9`, measure fixed dark-current/FPN bias floor `b²` (Eq. 9-3), and verify equicorrelated noise `ρ_n = 0.25` via `4,000` independent bursts (Eq. 9-4).
2. **Fixed Gain & Spatial Smoothing Trade-Offs (Sections 9.1.2 & 9.2, WE 9-1..9-3):** Digital gain preserves SNR without reducing capture noise, while `3×3` spatial smoothing blurs texture (`SE = 0.16` on `[0.2, 0.8, 0.2]`) and creates false colors across boundaries (`(2/3, 0, 1/3)` purple).
3. **Alignment, Robust Rejection & Effective Count `N_eff` (Sections 9.4–9.5, WE 9-7 & 9-9):** Misalignment produces structural error even with zero noise; robust rejection (`τ = 0.06` in `burst.py`) removes moving-object ghosts while lowering local accepted frame counts toward `1`.
4. **Equal-Integration Read-Noise Test & Budgets (Sections 9.1.5 & 9.6.3, WE 9-12):** Contrast `4` short high-ISO frames against `1` matched long low-ISO frame, and measure real `SENSOR_TIMESTAMP` capture spans alongside packed `RAW16` / float32 buffer budgets.

## 2. File Map

| Path | Role |
| --- | --- |
| [`burst.py`](burst.py) | Core T10 burst module: `reconstruct()` (unclipped equal-exposure alignment, shared-RGB robust rejection `τ = 0.06`, frame-0 fallback), `noise_trials()` (`4,000`-burst equicorrelated check for `ρ ∈ {0, 0.25}`), `generate()` (`24×32`, seed `1005`, `σ = 0.015`), and `experiment()`. |
| [`run_lab_l09.py`](run_lab_l09.py) | Main Lab L09 offline harness: component demo, WE 9-4..9-6 & 9-9 assertions, `burst.experiment()`, real `ch09_a17_burst_crops.npz` temporal scaling and equal-integration checks, and `--demos` for WE 9-1..9-12. |
| [`lab_l09_colab.ipynb`](lab_l09_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L09.1–L09.4, Worked Examples (`WE 9-1`–`9-12`), T10 burst sweep & `N_eff` map, 4,000-trial equicorrelated noise check, real `ISO 3200` burst crops, equal-integration & memory budgets, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch09.py`](analyze_ch09.py) | Full 23-frame `.raw16` + `JPEG` analyzer generating `ch09-burst-sweep.csv`, `ch09_a17_burst_crops.npz`, `ch09_summary.json`, `CH09_REPORT.md`, and Figures 9-6/9-7. |
| [`capture_ch09.py`](capture_ch09.py) | Route A live Android Camera2 capture script with auto-probed EV (`16× ISO 3200` burst, `2× ISO 800` long, `4× ISO 50` reference, `1×` HW ISP). |
| [`../../data/captures/ch09_a17/`](../../data/captures/ch09_a17/) | Committed lightweight dataset (`ch09_a17_burst_crops.npz`, `ch09-burst-sweep.csv`, `ch09_summary.json`, `CH09_REPORT.md`, `DRIVE_BACKUP.json`, `capabilities.json`, `capture_ledger.json`). |

*Note:* `burst.py` and `analyze_ch09.py` reuse `companion.chapter_08.registration` (no `registration.py` lives inside `chapter_09/`); `analyze_ch09.py` also imports `encode_srgb` from `companion.chapter_03.isp`. `companion.chapter_08.motion` is available for optional local-motion extensions.

## 3. How to Run Lab L09

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l09_colab.ipynb`](lab_l09_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_09/lab_l09_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch09_a17` burst crops and synthetic T10 burst tests (CPU-only, no large download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The compact unclipped linear crops ([`ch09_a17_burst_crops.npz`](../../data/captures/ch09_a17/ch09_a17_burst_crops.npz)) and summary tables are already committed:

```bash
# 1. Run the main Lab L09 verification harness
PYTHONPATH=english python3 -m companion.chapter_09.run_lab_l09 --data english/data/captures/ch09_a17 --output /tmp/ch09-l09

# 2. Include reproducible Worked Example demos (WE 9-1..9-7, 9-9, 9-12)
PYTHONPATH=english python3 -m companion.chapter_09.run_lab_l09 --data english/data/captures/ch09_a17 --output /tmp/ch09-l09 --demos

# 3. Run standalone T10 burst reconstruction & 4000-trial noise tests
PYTHONPATH=english python3 -m companion.chapter_09.burst --output /tmp/ch09-burst
```

### Option 2 — Full Route B (With 452.7 MB `.raw16` Archive from Google Drive)

1. Download `ch09_a17_dataset.tar.gz` (`452.7 MB`, `474,676,256` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/14-v3ZOoMYRVjNqvc7bnnANk0hdYJC4x7/view
   - Chapter folder: https://drive.google.com/drive/folders/16pUnlSnVLGM-FMUC5zHpTwI_3x3ty2Xv
2. Verify SHA-256, extract, and regenerate all CSVs, reports, and figures:

```bash
shasum -a 256 ~/Downloads/ch09_a17_dataset.tar.gz
# Expected: 1904f6135d4cd608895a9d3be53f9a152ca5418619476158bbcf531c9debf9c7
tar -xzf ~/Downloads/ch09_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_09.analyze_ch09 --data english/data/captures/ch09_a17 --figures english/figures-en/ch09
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Mount a Camera2 `FULL` or `LEVEL_3` Android phone facing a stationary dimly lit textured scene, connect via `adb`, and capture into a new directory:

```bash
PYTHONPATH=english python3 -m companion.chapter_09.capture_ch09 --serial <DEVICE_SERIAL> --out english/data/captures/ch09_live
PYTHONPATH=english python3 -m companion.chapter_09.analyze_ch09 --data english/data/captures/ch09_live --figures english/figures-en/ch09
```

## 4. Expected Results & What Each Number Teaches

### Synthetic T10 Burst Sweep (`burst.py`, `24×32`, seed `1005`, `σ = 0.015`, `τ = 0.06`)

| Scene | `N` | Method | Linear MSE | Moving-Region MSE | Mean `N_eff` | Input `float64` Bytes |
| --- | :---: | --- | ---: | ---: | ---: | ---: |
| `static` | `1` | `direct / aligned / robust` | `2.28e-4` | `2.41e-4` | `1.00` | `18,432` |
| `static` | `4` | `aligned` / `robust` | `5.73e-5` / `6.15e-5` | `5.52e-5` / `5.58e-5` | `3.91` / `3.87` | `73,728` |
| `static` | `9` | `direct` | `2.32e-2` | `2.45e-2` | `8.72` | `165,888` |
| `static` | `9` | `aligned` / `robust` | `2.71e-5` / `2.85e-5` | `2.07e-5` / `2.15e-5` | `8.72` / `8.61` | `165,888` |
| `motion` | `9` | `direct` | `2.49e-2` | `5.20e-2` | `8.72` | `165,888` |
| `motion` | `9` | `aligned` | `3.77e-3` | `6.00e-2` | `8.72` | `165,888` |
| `motion` | `9` | **`robust`** | **`4.23e-5`** | **`2.41e-4`** | **`8.12`** | `165,888` |

- **Why `robust` drops moving-region MSE `248×` (`6.00e-2 → 2.41e-4`):** Rejecting inconsistent frames restores single-frame MSE on the `6×8` moving block while keeping `aligned`-level averaging across the static background.

### 4,000-Trial Equicorrelated Noise Verification (`burst.py`, `σ = 0.03`, Eq. 9-4)

| `N` | `ρ_n` | Theory Variance | Observed Variance | Ratio |
| :---: | :---: | ---: | ---: | :---: |
| `1` | `0.00` / `0.25` | `0.000900` / `0.000900` | `0.000902` / `0.000920` | `1.00×` / `1.02×` |
| `4` | `0.00` / `0.25` | `0.000225` / `0.000394` | `0.000228` / `0.000385` | `1.01×` / `0.98×` |
| `9` | `0.00` / `0.25` | `0.000100` / `0.000300` | `0.000100` / `0.000301` | `1.00×` / `1.00×` |

### Real Android 17 Phone Highlights (`ch09_a17`, `CH09_REPORT.md`)

- **Disjoint temporal `1/N` scaling:** Full-res dark ROI scales `1.00×` (`N=1`) → `1.99×` (`N=2`) → `3.98×` (`N=4`) → **`7.99×`** (`N=8`); the compact `80×120` crop in `run_lab_l09.py` measures **`7.94×`**.
- **Bias floor & early clipping:** Against `ISO 50 / 368.97 ms`, fixed bias floor is **`b² = 1.924e-6` (`b = 0.00139`)**. In the dark-navy red channel, `8.27%` of unclipped values are `< 0`; early clamping biases the mean **`+2.61%`**.
- **Equal integration (`4×` short `ISO 3200` vs. `1×` long `ISO 800`):** On bright fabric weave (shot-noise limited), `N=4` (`41.16 dB`) nearly ties `1×` long (`40.99 dB`); in deep shadows (read-noise limited), `1×` long (`52.32 dB`) beats `N=4` (`50.23 dB`) by **`+2.09 dB`**.
- **Span & `RAW16` budget (`23.84 MiB/frame`):** `N=4` spans `699.9 ms` (`95.4 MiB`), `N=9` spans `1833.1 ms` (`214.6 MiB`), `N=16` spans `3366.3 ms` (`381.5 MiB`).

### Optional `--demos` Highlights

- **Demo A (WE 9-1, 9-2):** `2×` gain preserves SNR `3.333 → 3.333`; box average on `[0.2, 0.8, 0.2]` gives `0.40` (`SE = 0.16`) vs. flat `0.40` (`SE = 0.00`).
- **Demo B (WE 9-3):** `avg(R, R, B) = (0.667, 0.000, 0.333)` false purple.
- **Demo C (WE 9-4..9-6):** At `σ = 0.06`, `N = 1, 4, 9` variances `[0.0036, 0.0009, 0.0004]`, bias MSE `0.0008`, `ρ = 0.25` var `0.0012` (`std = 0.034641`).
- **Demo D (WE 9-7, 9-9):** Misaligned step average `[0, 0, 0.5, 1]` has MSE `0.0625`; moving pixel keeps `1/9`; `N_eff([1, 1, 0.5]) = 2.778`.
- **Demo E (WE 9-12):** `640×480` RGB `float32`: `N=1` `3,686,400 B` (`3.515625 MiB`), `N=4` `14,745,600 B` (`14.062500 MiB`), `N=9` `33,177,600 B` (`31.640625 MiB`).

## 5. Key Contract Checks & Pitfalls

1. **Keep `burst.py` and `CH09-L09-V1` scales separate:** `burst.py` uses `24×32`, `σ = 0.015`, `τ = 0.06` (`4,000` trials at `σ = 0.03`); the classroom spec uses `24×40`, `σ = 0.06`, `τ = 0.12`. Do not compare raw MSE across the two.
2. **Never clip negative RAW noise before averaging:** Early `max(x, 0)` turns zero-mean read noise into positive bias (`+2.61%` in `ch09_a17`).
3. **Report local `N_eff` alongside nominal `N`:** Moving pixels rejected back to frame 0 do not receive `N`-frame denoising.
4. **Re-running with the same seed reproduces the hash:** It verifies determinism, not extra independent repetitions.
