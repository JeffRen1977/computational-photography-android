# Chapter 13 Companion Code & Lab L13

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_13/lab_l13_colab.ipynb)

**Lab L13: *Fixed Degradation, Training, Mismatch, and Multi-Frame SR***

## 1. Purpose of Lab L13

Lab L13 teaches how to evaluate super-resolution (SR) as an **explicit forward-model and evidence problem**—fixing degradation, sampling phase, signal domain, lookahead, and compute budget—validated on both deterministic synthetic arrays (`T14`/`T15`) and real Android 17 phone (API 37) 12-bit linear-RAW, Wide/Telephoto, and `60`-frame handheld burst captures.

It verifies four core Chapter 13 concepts (Sections 13.1–13.6, Eqs. 13-1–13-2):

1. **Non-Uniqueness, Sampling Phase & DC Reproduction (Sections 13.1–13.2, Worked Examples 13-1–13-4 & 13-7):** Show three distinct signals collapsing to `[0.5, 0.5]` under pair averaging, confirm phase shifts alter both output length and values, verify constant-`0.4` Keys bicubic reproduction (`max|err| = 0.0`), and verify row-major `2×2` phase write-back ordering `[(0,0), (0,1), (1,0), (1,1)]`.
2. **In-Domain 2× SR & Single-Factor Mismatch (Sections 13.4 & 13.6, Worked Example 13-2):** Compare Keys bicubic, `40`-parameter ridge linear head (`sr.py`), and `228`-parameter `tanh` MLP (`chapter_14/learning.py`) on disjoint linear-RAW test ROIs (`matched_blur_p00`), then break the learned heads cleanly via single-factor phase mismatch (`(1, 1)`) and no-blur aliasing (triggering **`81`** unclipped out-of-range overshoots on `flat_hr`).
3. **Multi-Frame Sub-Pixel Coverage & Video Temporal Consistency (Sections 13.3 & 13.5, Worked Examples 13-5, 13-6, 13-9 & 13-10):** Show `4/4` real handheld sub-pixel quadrants yielding **`+3.03 dB`** blind (`+5.47 dB` oracle) under point sampling versus only **`+0.49 dB`** with `3×3` pre-blur, and expose the frozen Frame-0 video cheat (`0.000` raw diff, collapsed **`22.65 dB`** target PSNR).
4. **Memory, MAC Counts & Real CPU Latency (Section 13.6.3, Worked Examples 13-12 & 13-13):** Confirm `4×` RGB float32 payload growth for `2×` scaling (`10.55 → 42.19 MiB` for `720p → 1440p`) and verify `linear-40` (`33.18M` MACs, `~33.6 ms` CPU) matches or slightly beats `T15 MLP-228` (`191.69M` MACs, `5.78×`, `~133.4 ms` CPU) on these linear-RAW ROIs.

## 2. File Map

| Path | Role |
| --- | --- |
| [`sr.py`](sr.py) | Core Chapter 13 T14 module: `scene` (synthetic generator), `degrade` (optional `3×3` box blur + phase-indexed `2×` decimation), `patches` (edge-replicated `3×3` + bias), `targets` / `assemble` (`2×2` row-major phase pack/scatter), `fit_linear` (ridge regression), `bilinear`, and `experiment` (45-row benchmark across seeds `300..304`). |
| [`run_lab_l13.py`](run_lab_l13.py) | 8-check offline & real-device Lab L13 verification runner (analytical contracts, real RAW in-domain/mismatch/JPEG transfer, Wide+Tele caveat, `13B` multi-frame & video temporal checks, T14 regression + T15 finite-difference backprop check), plus `--demos` for Worked Examples 13-1–13-13. |
| [`lab_l13_colab.ipynb`](lab_l13_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L13.1–L13.8, live linear-RAW `2×` SR, phase/blur mismatch & OOR ringing, JPEG transfer, `13B` multi-frame sub-pixel SR, video cheat vs. MAC/latency reality, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch13.py`](analyze_ch13.py) | Full-archive analyzer (includes `keys_bicubic_2x` and `interior_metrics`) generating `ch13_single_image_sr.csv`, `ch13_multiframe_sr.csv`, `ch13_a17_compact.npz`, `ch13_summary.json`, `CH13_REPORT.md`, and Figures 13-6 & 13-7. |
| [`capture_ch13.py`](capture_ch13.py) | Route A live Android Camera2 capture harness (`13A` 4× `4080×3064` 12-bit RAW+JPEG & Wide+Tele optical pairs; `13B` 60-frame `1280×960` handheld burst). |
| [`../../data/captures/ch13_a17/`](../../data/captures/ch13_a17/) | Lightweight committed dataset (`ch13_single_image_sr.csv`, `ch13_multiframe_sr.csv`, `ch13_a17_compact.npz`, `ch13_summary.json`, `CH13_REPORT.md`, `manifest_sha256.json`, and `DRIVE_BACKUP.json`). |

*Note:* The shared T15 `228`-parameter `tanh` MLP lives in [`../chapter_14/learning.py`](../chapter_14/learning.py) (imported read-only by `run_lab_l13.py`).

## 3. How to Run Lab L13

Run all commands from the repository root (`PYTHONPATH=english` is required for module imports).

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l13_colab.ipynb`](lab_l13_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_13/lab_l13_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the real `ch13_a17` linear-RAW/JPEG crops, burst tables, and fitted weights (CPU-only, zero extra installs, no archive download required).

### Option 1 — Instant Offline Run (No Large Download Needed)

All CSVs, JSON summaries, and the compact `160×160` crop + fitted-weights pack ([`ch13_a17_compact.npz`](../../data/captures/ch13_a17/ch13_a17_compact.npz)) are already committed:

```bash
# 1. Run the 8-check offline + real Android 17 Lab L13 verification runner
PYTHONPATH=english python3 -m companion.chapter_13.run_lab_l13 --data-dir english/data/captures/ch13_a17

# 2. Include reproducible Worked Example demos (WE 13-1..13-13)
PYTHONPATH=english python3 -m companion.chapter_13.run_lab_l13 --data-dir english/data/captures/ch13_a17 --demos

# 3. Run standalone T14 linear SR & T15 NumPy MLP backprop baselines
PYTHONPATH=english python3 -m companion.chapter_13.sr --output /tmp/ch13-sr
PYTHONPATH=english python3 -m companion.chapter_14.learning --output /tmp/ch13-learning
```

### Option 2 — Full Route B (With 129.2 MB Archive from Google Drive)

To re-run `analyze_ch13.py` on the full RAW, Wide/Telephoto, and 60-frame handheld `I420` + gyroscope archive:

1. Download `ch13_a17_dataset.tar.gz` (`129.2 MB`, `135,494,116` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1ZcTDPTo7Ks5jC2EjygRRZ1RGvA4Is9DJ/view
   - Chapter folder: https://drive.google.com/drive/folders/1wcMLwP3mdtqFXJj10jU9I5oHRWR6ggzw
2. Verify SHA-256, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch13_a17_dataset.tar.gz
# Expected: 7d50397fb34896c3947d22c602ffd2e640a4703ea0fb8236c55b8da1992dbf3a
tar -xzf ~/Downloads/ch13_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_13.analyze_ch13 --data-dir english/data/captures/ch13_a17 --fig-dir english/figures-en/ch13
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect an Android phone with the shared `BookCamCapture` APK via `adb` and run:

```bash
PYTHONPATH=english python3 -m companion.chapter_13.capture_ch13 --take 13A
PYTHONPATH=english python3 -m companion.chapter_13.capture_ch13 --take 13B
PYTHONPATH=english python3 -m companion.chapter_13.analyze_ch13 --data-dir english/data/captures/ch13_a17 --fig-dir english/figures-en/ch13
```

## 4. Expected Results & What Each Number Teaches

### 8-Check Lab L13 Runner Summary (`ALL PASS 8/8`)

| Check | Key Verified Metrics | Takeaway |
| --- | --- | --- |
| 1. Analytical contracts | `const_err = 0.0e+00`, `10.55 → 42.19 MiB`, `33,177,600` MACs (`4×`: `132,710,400`) | Verifies Keys DC reproduction, phase packing, memory scaling (`s²`), and MAC budgets. |
| 2. In-domain linear-RAW `2×` SR | Text: bic `34.91`, lin40 `35.85`, MLP `35.84 dB` · Fabric: bic `35.18`, lin40 `37.32 dB` (`+2.15 dB`) | The `40`-parameter linear head matches or beats the `228`-param MLP at `~4×` faster CPU runtime. |
| 3. Single-factor mismatch | `p11`: lin40 `30.58` (`<` nearest `32.75 dB`) · `no_blur`: lin40 `31.58` (`<` bic `35.37 dB`), flat OOR **`81`** | Changing phase or omitting pre-blur flips a winning model into negative gain and overshoot ringing. |
| 4. Cross-domain JPEG transfer | Fine texture: bilinear `22.84` `<` RAW-trained `24.56` `<` JPEG-trained `25.02 dB` | Signal domain (linear RAW vs. gamma/sharpened JPEG) shifts optimal phase weights. |
| 5. Wide+Tele optical caveat | `mag = 2.829×`, exp `7.67` vs. `23.9 ms` (`3.12×`), skew **`15.587 ms`** | Real optical pairs from two sensors are not pixel-aligned, same-exposure ground truth. |
| 6. `13B` handheld multi-frame SR | `4/4` quadrants (burst; `3/4` at `N=4`) · point: `+3.03 dB` blind / `+5.47 dB` oracle · pre-blur: **`+0.49 dB`** | Extra frames only recover high frequencies when phases are complementary and blur does not erase them first. |
| 7. `13B` video SR & frozen cheat | Centered (`66.7 ms`): `28.62 dB` (`flk = 0.0247`) `>` single `27.50 dB` · frozen cheat: `22.65 dB` (`0.000` raw diff) | Raw frame-difference metrics reward freezing; always measure target-time PSNR and MC flicker. |
| 8. T14 regression & T15 backprop | T14 rows `= 45`, max finite-diff grad err **`1.93e-10`** | Confirms exact analytical backpropagation (`< 1e-7` gate) on `chapter_14/learning.py`. |

### Standalone Baselines

- `companion.chapter_13.sr`: `SR: 45 comparisons` (`linear-weights.npy`, `sr.json`).
- `companion.chapter_14.learning`: `selected_epoch = 97`, `validation_mse = 0.0005774509692253813`, `feature_weight_change_l2 = 1.479561840828168`, `optimizer_steps = 1270` (~`0.24 s`).

### Optional `--demos` Highlights

- **Demo A (WE 13-1/13-2):** `[0,1,0,1]`, `[0.5,0.5,0.5,0.5]`, and `[0.2,0.8,0.8,0.2]` all average to `[0.5, 0.5]`; `[0,0,1,1,0,0]` yields `[0.0, 1.0, 0.0]` at phase 0 vs. `[0.5, 0.5]` at phase 1.
- **Demo B (WE 13-3/13-4):** Constant `0.4` error `0.0e+00`; smoothness penalty `(x1 − x0)²` selects `[0.5, 0.5]` (`0.0`) over `[0, 1]` (`1.0`).
- **Demo C (WE 13-5/13-6):** Interleaving even `[0.1, 0.7]` + odd `[0.4, 0.2]` recovers `[0.1, 0.4, 0.7, 0.2]`; `3/4` supported coverage remains `75.0%` after filling the fourth pixel.
- **Demo D (WE 13-7/13-8):** `assemble([[0.1,0.2,0.3,0.4]])` gives `[[0.1, 0.2], [0.3, 0.4]]`; conditional mean `0.5` achieves MSE `0.25` vs. `0.50` for hard `0`/`1`.
- **Demo E (WE 13-9..13-13):** `±2`-frame lookahead at `30 fps` = `66.67 ms`; frozen cheat diff `0.0` / error `0.2`; equal-area MSE `0.025 → 0.029`; `720p → 1440p` `10.546875 → 42.1875 MiB`; MACs `33,177,600` (lin40) vs. `191,692,800` (MLP-228, `5.78×`) vs. `132,710,400` (`4×` linear).

## 5. Key Contract Checks & Pitfalls

1. **Report unclipped out-of-range counts (`out_of_range`):** Cubic kernels and deblurring heads have negative weights; silently clipping to `[0, 1]` hides ringing overshoot (like the `81` OOR pixels on `flat_hr` under no-blur mismatch).
2. **Do not confuse `CH13_REPORT.md` JPEG rows with `W_lin_jpg`:** In `CH13_REPORT.md`, `isp_srgb_jpeg` evaluates the *RAW-trained* `Linear-40` (`24.56 dB` on fine texture); `run_lab_l13.py` Check 4 compares it against the *JPEG-trained* `W_lin_jpg` (`25.02 dB`). Also note on `matched_blur_p00` `fine_texture`, Keys bicubic is `35.1751 dB` exact (`35.18 dB` in `run_lab_l13.py`, vs. `35.17 dB` in `CH13_REPORT.md` from IEEE-754 formatting of CSV value `35.175`).
3. **Keep `sr.py` ridge defaults and real-device fits distinct:** `fit_linear` defaults to `ridge = 0.001` for T14 synthetic runs; `analyze_ch13.py` passes `ridge = 0.01` for real-device fits.
4. **Never scale CPU milliseconds linearly from MACs:** Measure actual runtime on target hardware—bandwidth, quantization, and operator support dominate mobile latency (see Chapter 17).
