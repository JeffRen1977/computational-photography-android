# Chapter 14 Companion Code & Lab L14

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_14/lab_l14_colab.ipynb)

**Lab L14: *Residual Models, Packed-RAW Training, Ablations, and Contract Audits***

## 1. Purpose of Lab L14

Lab L14 tests learning-based ISP principles on real paired 12-bit Android Camera2 `RAW_SENSOR` (`GBRG`) and Teacher JPEG captures (captured on an Android 17 phone, API 37), alongside a deterministic NumPy backpropagation baseline (`learning.py`).

It verifies four core Chapter 14 concepts (Sections 14.1–14.6):

1. **RAW Data Contracts & Supervision Target Domain (Sections 14.1.1 & 14.2.1–14.2.2, Worked Examples 14-1, 14-3, 14-4):** Confirm `4080×3064` 12-bit `GBRG` layout (`bl = 255.816`, `wl = 4095`, `span = 3839.184`, `0.0%` saturation on the clean reference, max EV linearity error `2.11%`), enforce normalization by `(white − black)` rather than `white` alone, and audit how Phone Teacher JPEG applies lens-shading correction and S-curve tone mapping relative to linear RAW (`middle` gray: `linear = 0.344`, standard sRGB `= 0.621`, Teacher JPEG `= 0.269`).
2. **Traditional vs. Hybrid-45 vs. Packed-RAW MLP-1188 (Sections 14.3 & 14.5.1, Eqs. 14-2 & 14-3):** Compare bilinear baseline `B(u)`, `Hybrid-45` (`180 B` trainable / `404 B` total float32), `Packed Lin-37`, and two-layer `Packed MLP-1188` (`4,752 B` float32) on disjoint test ROIs in **unclipped linear RGB**, with analytical backpropagation verified by centered finite differences (`max |grad_analytic − grad_fd| = 2.73e-10`).
3. **Single-Factor Ablations & Feature Learning (Section 14.5.2, Worked Example 14-11):** Separate `Frozen-W1` (`||ΔW1|| = 0.0`, val MSE `0.000917` vs. full epoch-58 `0.000185`, `||ΔW1|| = 3.4713`) and two independent `Hybrid-45` ablations on `ISO 3200` (`No-Exp-Aug` loses `1.28–2.05 dB`; `No-Edge-Loss η = 0` stays within `0.04 dB`, kept honestly).
4. **Contract Violations, Cross-Illumination & Full-Resolution Memory (Sections 14.2.1, 14.5.4 & 14.6.3, Worked Examples 14-3, 14-4, 14-10, 14-12, 14-13):** Show that breaking the RAW contract (`b = 0` → `7.52 dB`, `+1 px` phase shift → `15.19 dB`, missing `[1.6, 0.8, 0.6]` light metadata → `16.80 dB`) dwarfs model-architecture differences, and that `12.50 MP` activation memory (`150.01 MB` 3-ch, `3,200.29 MB` 64-ch) dominates parameter storage (`180 B` / `4,752 B`).

## 2. File Map

| Path | Role |
| --- | --- |
| [`learning.py`](learning.py) | Deterministic T15 explicit NumPy backpropagation and Adam baseline (`tanh` hidden layer `16`, `lr = 0.003`, `batch = 288`, `max_epochs = 180`, `patience = 30`) with `frozen_features` and `paired_flip` ablations (imports `companion.chapter_03` / `chapter_13`). |
| [`run_lab_l14.py`](run_lab_l14.py) | Main 8-check Lab L14 verification runner on lightweight CSVs, JSON summaries, and `ch14_a17_compact.npz` (no `.raw16`/`.jpg` binaries required), plus `--demos` for Worked Examples 14-1, 14-3, 14-4, 14-6, 14-7, 14-10, and 14-12. |
| [`lab_l14_colab.ipynb`](lab_l14_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through `GBRG` EV linearity, Teacher JPEG target audit, live `ISO 3200` `Hybrid-45` vs. `Packed MLP-1188` reconstruction, learning curves, ablations, contract failures, memory budgets, `8/8` checks, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch14.py`](analyze_ch14.py) | Full `12`-frame `4080×3064` analyzer training `Hybrid-45`, `Packed Lin-37`, and `Packed MLP-1188` plus ablations, contract/illuminant audits, Teacher JPEG comparison, CSVs/NPZ/report, and Figures 14-6 & 14-7. |
| [`capture_ch14.py`](capture_ch14.py) | Route A live Android Camera2 paired `RAW_SENSOR` + JPEG exposure-ladder capture script (`--take 14A` or `14B`, requires the shared `BookCamCapture` APK). |
| [`../../data/captures/ch14_a17/`](../../data/captures/ch14_a17/) | Real-device dataset (`ch14_summary.json`, `ch14_model_comparison.csv`, `ch14_contract_and_transfer.csv`, `ch14_learning_curve.csv`, `ch14_a17_compact.npz`, `CH14_REPORT.md`, `DRIVE_BACKUP.json`, and `14A_primary/` frames). |

## 3. How to Run Lab L14

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l14_colab.ipynb`](lab_l14_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_14/lab_l14_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–6 on the committed `ch14_a17` CSVs, JSON summaries, and `ch14_a17_compact.npz` (CPU-only, no PyTorch or `216.5 MB` download needed).

### Option 1 — Instant Offline Run (Uses Committed CSVs, JSON & Compact NPZ)

```bash
# 1. Run the 8-check Lab L14 verification harness
PYTHONPATH=english python3 -m companion.chapter_14.run_lab_l14 --data-dir english/data/captures/ch14_a17

# 2. Include reproducible Worked Example demos (WE 14-1, 14-3, 14-4, 14-6, 14-7, 14-10, 14-12)
PYTHONPATH=english python3 -m companion.chapter_14.run_lab_l14 --data-dir english/data/captures/ch14_a17 --demos

# 3. Run the deterministic T15 NumPy backpropagation baseline
PYTHONPATH=english python3 -m companion.chapter_14.learning --output /tmp/ch14-learning
```

### Option 2 — Full Route B (With `216.5 MB` Compressed Archive from Google Drive)

To re-run `analyze_ch14.py` end to end from the archived `12`-frame `RAW_SENSOR` + JPEG capture:

1. Download `ch14_a17_dataset.tar.gz` (`216.5 MB`, `227,067,977` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1APDyLEv1TNyzTOAzFn500oKIEUIVp6ll/view
   - Chapter folder: https://drive.google.com/drive/folders/1MwoQO4gOMZB5XXuT7jkYF4hpxrF__0JG
2. Verify the SHA-256 checksum, extract, and analyze:

```bash
shasum -a 256 ~/Downloads/ch14_a17_dataset.tar.gz
# Expected: 51de25ed7c2453e1d5bcf9941733bf5deddfded51152619ad403e877768560ce
tar -xzf ~/Downloads/ch14_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_14.analyze_ch14 --data-dir english/data/captures/ch14_a17 --fig-dir /tmp/ch14-figs
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Mount a Camera2 `FULL` or `LEVEL_3` Android phone facing a stationary color/gray/edge scene, connect via `adb`, and capture `14A` (primary illuminant) and optional `14B` (shifted illuminant):

```bash
PYTHONPATH=english python3 -m companion.chapter_14.capture_ch14 --take 14A --out english/data/captures/ch14_a17
PYTHONPATH=english python3 -m companion.chapter_14.capture_ch14 --take 14B --out english/data/captures/ch14_a17
```

## 4. Expected Results & What Each Number Teaches

### `run_lab_l14.py` 8-Check Verification (`ch14_a17`, `8/8 PASS`)

- **Check 1 (Analytical contracts, Ex. 14-1/4/6/7/10/13):** `u = 0.500` vs. wrong `/1024` `0.46875`; linear residual `[0.2, 0.4, 0.6] + [0.01, -0.02, 0] = [0.21, 0.38, 0.6]`; `MAE = 1/15`, `MSE = 1/150`; weights `180 B` (`Hybrid-45`) / `4,752 B` (`Packed MLP-1188`) vs. `12.50 MP` `3`-ch `150.01 MB` / `64`-ch `3,200.29 MB`.
- **Check 2 (Real 12-bit GBRG RAW contract):** `4080×3064 GBRG`, `bl = 255.816`, `wl = 4095`, `sat = 0.0%`, max EV linearity error `2.11%`.
- **Check 3 (`128×128` compact `checker_edges`, `ISO 3200`):** `Trad B = 23.06` → `Hybrid-45 = 29.66` → `PackLin-37 = 31.30` → `PackMLP-1188 = 33.22 dB` (`Frozen-W1 = 25.33 dB`).
- **Check 4 (L14-RAW selection & Frozen-W1):** Real-device `Packed MLP-1188` selects epoch `58` (`val_mse = 0.000185`, `||ΔW1|| = 3.471`) vs. `Frozen-W1` epoch `72` (`val_mse = 0.000917`, `||ΔW1|| = 0.0`).
- **Check 5 (Two independent `Hybrid-45` ablations on `ISO 3200`, `256×256` CSVs):** `No-Exp-Aug` drops `1.28–2.05 dB`; `No-Edge-Loss (η = 0)` max `|Δ| = 0.04 dB`.
- **Check 6 (Contract violations & cross-illumination):** Live `128×128` match `37.8 dB` vs. `+1 px` phase shift `14.9 dB`; CSV `color_patches` matched `36.942 dB`, new light `[1.6, 0.8, 0.6]` with meta `36.914 dB` vs. no meta `16.801 dB`, `+1 px` phase `15.191 dB`, `b = 0` `7.521 dB`.
- **Check 7 (Teacher ISP target audit):** `middle` gray `linear = 0.344`, standard sRGB `= 0.621`, Teacher JPEG `= 0.269` (LSC + S-curve).
- **Check 8 (Finite-difference backprop):** `max |grad_analytic − grad_fd|` across `W1` & `W2` = `2.73e-10` (`< 1e-8`).

### `learning.py` Deterministic Baseline (T15 Synthetic Scenes)

- Selects epoch `97` (`val_mse = 0.00057745`, `||ΔW1|| = 1.4796`, `1,270` optimizer steps) vs. `frozen_features` epoch `164` (`val_mse = 0.00058998`, `||ΔW1|| = 0.0`, `1,800` steps) and `paired_flip` epoch `45` (`val_mse = 0.00057578`, `||ΔW1|| = 1.2866`, `750` steps).

### Held-Out `256×256` CSV Snapshot (`ch14_model_comparison.csv`, `14A_noisy_iso3200`)

| ROI | Trad. `B(u)` | Hybrid-45 | Hybrid `η=0` | Hybrid No-Aug | Packed Lin-37 | Packed MLP-1188 | Frozen-W1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `color_patches` | `25.65` | `31.81` | `31.82` | `30.32` | `33.71` | **`34.33`** | `27.91` |
| `neutral_gray` | `26.19` | `32.56` | `32.53` | `30.98` | `34.30` | **`35.62`** | `28.63` |
| `checker_edges` | `24.23` | `30.73` | `30.69` | `28.69` | `32.37` | **`34.04`** | `26.52` |
| `woven_fabric` | `27.94` | `33.94` | `33.94` | `32.66` | `35.79` | **`36.07`** | `30.36` |

## 5. Key Contract Checks & Pitfalls

1. **Keep synthetic L14-RAW and real-device `ch14_a17` runs separate:** The textbook synthetic L14-RAW run selects epoch `122` (`val_mse ≈ 7.69e-5`, white `1023`, span `959`), whereas real-device `ch14_a17` selects epoch `58` (`val_mse = 1.852e-4`, `bl = 255.816`, `wl = 4095`).
2. **Do not confuse `w = 1024` (span `960`) with RAW-v1 `w = 1023` (span `959`):** Run `--demos` to see both side by side (`0.500000` vs. `0.500521` vs. wrong `/1024` `0.46875`).
3. **Evaluate numerical metrics in unclipped linear RGB:** Clip only inside the common sRGB display function so clipping cannot hide out-of-range errors (`wrong_black_level` produces `17,349` out-of-range samples).
4. **Equal maximum epochs ≠ equal training work:** Always log `selected_epoch` and `optimizer_steps` alongside early-stopped ablations.
