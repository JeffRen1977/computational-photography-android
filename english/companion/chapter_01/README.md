# Chapter 01 Companion Code & Lab L01

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_01/lab_l01_colab.ipynb)

**Lab L01: *Prepare an Interpretable Comparison Report from Real Android Camera2 Data***

## 1. Purpose of Lab L01

Lab L01 teaches how to design and execute a **fair, reproducible, evidence-backed image comparison** on real 12-bit Android Camera2 `RAW_SENSOR` captures (captured on an Android 17 phone, API 37)—without relying on synthetic toy arrays or unverified camera requests.

It validates three core Chapter 1 concepts:

1. **Unclipped Linear Normalization & Flat-vs-Edge Filtering Trade-off (Sections 1.1 & 1.3.1, Lab L01.2–L01.3):** Extracts one Bayer green sub-channel (`G1`), linearizes it via `x = (v - b) / (w - b)` (`b = 256`, `w = 4095`, usable span `W = 3839 DN`) **without clipping**, scales a `50 ms` high-SNR reference (`X`) to the `1 ms` input (`A`) using the actual exposure ratio `t_A / t_ref`, and applies endpoint-replicated 3-sample (`B`, Eq. 1-5) and 5-sample (`C`, Eq. 1-6) box averages directly to `A`. Evaluating `MAE_Omega(Z)` (Eq. 1-7) over frozen non-overlapping flat (`Omega_f = [0, 52) U [76, 128)`, 104 samples) and edge (`Omega_e = [58, 70)`, 12 samples) index sets proves that smoothing reduces flat-region noise while widening step boundaries.
2. **Request-vs-Result Metadata Audit (Sections 1.4.2 & 1.6.5, Exp 1B):** Comparing `CaptureRequest` targets against actual `TotalCaptureResult` metadata across all 12 frames exposes silent HAL low-end clamping (`0.010 ms -> 0.041 ms`, `+305.60%`), row-readout-time rounding (`1.000 ms -> 0.994 ms`, `5.000 ms -> 4.989 ms`), and highlight saturation (`500 ms` honored at `499.983 ms` with `63.64%` of pixels clipped at `4095 DN`).
3. **Single-Factor Exposure vs. Analog Gain Trade-off (Section 1.1.2, Exp 1C):** Comparing `10 ms / ISO 100` against `5 ms / ISO 200` shows nearly identical linear brightness (`RAW mean 0.0606 vs. 0.0603`), yet halving photon collection drops the 2D `32×32` white-patch `G1` SNR from `33.33` to `24.09` (ratio `1.384`, close to the shot-noise limit `√2 = 1.414`).

## 2. File Map

| Path | Role |
| --- | --- |
| `run_lab_l01.py` | Main Lab L01 harness: auto-loads full `.raw16` frames when present or falls back to the bundled `ch01_l01_scanline.npz`; prints Table 1-7, Exp 1B request-vs-result audit, and Exp 1C exposure-vs-gain audit; writes `lab_l01_tables.md` and `lab_l01_scanline.png`. |
| `lab_l01_colab.ipynb` | Step-by-step interactive Google Colab / Jupyter notebook walking through L01.1–L01.6, Equations (1-1)–(1-7), Table 1-7, Exp 1B/1C plots, radius-sweep trade-off, and Guiding Questions (`Q1`–`Q4`). |
| `capture_ch01.py` | Route A live Android Camera2 capture script (records the 12-frame `1A`/`1B`/`1C` suite using the shared capture APK). |
| `analyze_ch01.py` | Full 12-frame `.raw16` + `.jpg` analyzer generating `ch01_summary.json`, `CH01_REPORT.md`, `ch01_comparison.png`, and `ch01_exp_verification.png`. |
| `../../data/captures/ch01_a17/` | Real-device dataset directory containing `CH01_REPORT.md`, `ch01_summary.json`, `ch01_l01_scanline.npz` (`4.5 KB`), `capabilities.json`, `capture_ledger.json`, `manifest_sha256.json`, and verification plots. |

## 3. How to Run Lab L01

Run commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l01_colab.ipynb`](lab_l01_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_01/lab_l01_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–7 on the real `ch01_a17` scanline (~55 KB, CPU-only, works on the free Colab tier and with Gemini AI Pro).

### Option 1 — Instant Offline Run (No Large Download Needed)

When `.raw16` files are not extracted locally, `run_lab_l01.py` automatically falls back to the bundled real 128-pixel `G1` scanline ([`ch01_l01_scanline.npz`](../../data/captures/ch01_a17/ch01_l01_scanline.npz), all 12 frames) alongside [`ch01_summary.json`](../../data/captures/ch01_a17/ch01_summary.json) and [`capture_ledger.json`](../../data/captures/ch01_a17/capture_ledger.json):

```bash
# Default run (auto-selects .raw16 if present, else ch01_l01_scanline.npz)
python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_a17

# Force the bundled scanline or customize outputs
python3 english/companion/chapter_01/run_lab_l01.py --source npz --out-dir /tmp/l01-out
python3 english/companion/chapter_01/run_lab_l01.py --no-plot
```

### Option 2 — Full Route B (With Full `.raw16` Frames from Google Drive)

To run custom `--row-frac` / `--width` scanlines, rebuild `ch01_l01_scanline.npz` (`--export-scanline`), or regenerate full 12-frame figures via `analyze_ch01.py`:

1. Download `ch01_a17_dataset.tar.gz` (`315 MB`) from Google Drive:
   - Archive: https://drive.google.com/file/d/1tdOkVh1_x112jtUywOOGKS82L6mSB0PZ/view
   - Chapter folder: https://drive.google.com/drive/folders/1gYwpctOUONuYf9PrxxoJPai1jmPfJm4a
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch01_a17_dataset.tar.gz
# Expected: c5242a568395a7d6dafb0a53a0229f14fa838e02eebc840bdd8ead7650bfd389
tar -xzf ~/Downloads/ch01_a17_dataset.tar.gz -C english/data/captures/
python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_a17
python3 english/companion/chapter_01/analyze_ch01.py --data-dir english/data/captures/ch01_a17
```

*(Use `run_lab_l01.py --export-scanline` after extracting `.raw16` if you want to regenerate `ch01_l01_scanline.npz`.)*

### Option 3 — Live Capture Route A (Own RAW-Capable Android Phone via `adb`)

Requires an Android phone with Camera2 `FULL` or `LEVEL_3` (`RAW_SENSOR` + `MANUAL_SENSOR`) capability facing a static gray/color/checkerboard test chart:

```bash
bash english/companion/common/build_apk.sh
adb -s <DEVICE_SERIAL> install -r -g english/companion/common/build/book-camcapture.apk
python3 english/companion/chapter_01/capture_ch01.py --serial <DEVICE_SERIAL> --out english/data/captures/ch01_mydevice
python3 english/companion/chapter_01/analyze_ch01.py --data-dir english/data/captures/ch01_mydevice
python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_mydevice
```

Always pass `--out` to a new folder: without it, `capture_ch01.py` and `analyze_ch01.py` write into `ch01_a17` and overwrite the archived book dataset. Your phone gives different numbers from the `ch01_a17` values below; if the strongest step in your chart is not on the default row, move the scanline with `--row-frac`.

## 4. Expected Key Results (`ch01_a17`)

Running `run_lab_l01.py --data-dir english/data/captures/ch01_a17` first prints `Sanity checks (L01.5) ... PASS`, then three tables and writes `lab_l01_tables.md` + `lab_l01_scanline.png`:

- **Table 1-7 — Frozen 1D Scanline (`G1` row `750`, cols `[1180, 1308)`, `|Omega_f| = 104`, `|Omega_e| = 12`, `scale = 0.01988`):**

  | Method | Flat MAE (`Omega_f`) | Edge MAE (`Omega_e`) | All MAE | Flat ResStd (`Omega_f`) |
  | --- | ---: | ---: | ---: | ---: |
  | Input `A` (raw, `0.994 ms`) | `0.000347` | `0.000167` | `0.000322` | `0.000431` |
  | 3-sample avg `B` (Eq. 1-5) | `0.000217` | `0.000353` | `0.000232` | `0.000253` |
  | 5-sample avg `C` (Eq. 1-6) | `0.000187` | `0.000600` | `0.000228` | `0.000200` |

  > **Metric distinction:** `Flat ResStd` above is the **1D scanline residual std** `std(Z - X)` over `Omega_f`. It is a different quantity from `flat_patch_g1_std` in `ch01_summary.json` (Exp 1C), which is the **2D std** of the `32×32` uniform white `G1` patch (`rows 740:772, cols 1340:1372`).

- **Exp 1B Audit Highlights:** `0.010 ms` clamped to `0.041 ms` (`+305.60%`); `1.000 ms -> 0.994 ms` (`-0.63%`); `5.000 ms -> 4.989 ms` (`-0.22%`); `500.000 ms -> 499.983 ms` (`63.64%` RAW saturated).
- **Exp 1C Audit Highlights:** `10 ms / ISO 100` (`RAW mean 0.0606`, `patch SNR 33.33`) vs. `5 ms / ISO 200` (`RAW mean 0.0603`, `patch SNR 24.09`, ratio `1.384` vs. `√2 = 1.414`).

For full device context and contact sheets, see [`CH01_REPORT.md`](../../data/captures/ch01_a17/CH01_REPORT.md).
