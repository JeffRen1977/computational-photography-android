# Chapter 07 Companion Code & Lab L07

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_07/lab_l07_colab.ipynb)

**Lab L07: *Six-Configuration Parameter Sweep and Reproducible Trade-Offs***

## 1. Purpose of Lab L07

Lab L07 turns image-quality evaluation into a **frozen, falsifiable experimental contract**—separating development selection from independent validation, pairing metrics across identical inputs, reporting regional failures, and refusing to hide trade-offs behind a single average—validated on `CH07-L07-V1` synthetic scenes, 12 paired bootstrap scenes, and real 12-bit Android Camera2 `GBRG` RAW crops (captured on an Android 17 phone, API 37).

It verifies four core Chapter 7 concepts (Sections 7.1–7.6):

1. **Exact Metric, Domain & Boundary Contracts (Sections 7.3–7.4, Eqs. 7-1–7-3, Worked Examples 7-4, 7-5, 7-7, 7-8):** Verify self-SSIM `= 1.0` (`0.999999999999999`), non-repeating mirror reflection (`0.50` vs. replicated `0.25`), joint `MAX` rescaling invariance (`PSNR = 37.6193 dB`), and `1`-pixel shift penalty (`6.0206 dB`).
2. **Six-Configuration `(s, α)` Grid & Independent Validation Failure Retention (Sections 7.4–7.5, Eqs. 7-4 & 7-6, Worked Example 7-10):** Sweep `s ∈ {0, 1} × α ∈ {0.0, 0.5, 1.0}` across `dev_a/dev_b` and `val_a/val_b`. Under frozen dev limits (`dark_mse ≤ 0.001`, `texture_mse ≤ 0.009`, `edge_excursion ≤ 0.06`, `reads ≤ 41472`), only `s1_a0.0` is feasible on dev—and fails independently on both `val_a` (`texture_mse = 0.014691 > 0.009`) and `val_b` (`edge_excursion = 0.064127 > 0.06`).
3. **12-Scene Paired Bootstrap & Sign Reversal (Section 7.5.2, Eq. 7-5):** Show that `box3` smoothing improves full-image MSE (`mean Δ = +0.00174`, 95% CI `[+0.00146, +0.00199]`) while simultaneously degrading the edge ROI (`mean Δ = −0.00874`, 95% CI `[−0.01092, −0.00664]`).
4. **Real Android 17 `ISO 3200` RAW & No-Reference Proxy Trap (Section 7.6.5, Worked Example 7-12):** On the committed `ch07_a17_crops.npz` crop, verify `s1_a0.0` (`54.85 dB`) `>` raw `s0_a0.0` (`47.47 dB`) `>` sharpened `s0_a1.0` (`42.64 dB`) against the 10-frame mean-matched `ISO 50` empirical reference.

## 2. File Map

| Path | Role |
| --- | --- |
| [`iqa_tuning.py`](iqa_tuning.py) | Core Chapter 7 engine: `lowpass_3x3_mirror` (non-repeating mirror), `process_six_grid` (Eqs. 7-4 & 7-6), `mse_psnr` (Eqs. 7-1 & 7-2), `ssim_map_valid` & `ssim_roi` (Eq. 7-3, `11×11`, `σ = 1.5`), `edge_excursion`, `pareto_nondominated`, `build_l07_scene`, and `run_l07_synthetic`. |
| [`evaluation.py`](evaluation.py) | `T07` paired scene evaluation: `box3` (endpoint-replicated `3×3` box filter), `mse` (common-mask validator rejecting shape mismatch, empty mask, and non-finite values), `paired_interval` (95% bootstrap CI, Eq. 7-5), and 12-scene sign-reversal `experiment()`. |
| [`run_lab_l07.py`](run_lab_l07.py) | Main Lab L07 runner: executes `run_l07_synthetic`, `evaluation.experiment`, real Android 17 `ISO 3200` crop check (`ch07_a17_crops.npz`), and `--demos` for WE 7-1, 7-4, 7-5, 7-7, 7-8, 7-11, plus `evaluation.mse()` contract checks. |
| [`lab_l07_colab.ipynb`](lab_l07_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L07.1–L07.4, Worked Examples (`WE 7-1`–`7-11`), the 6-config `(s, α)` grid and retained validation failures, 12-scene paired bootstrap, real `ISO 3200` crops, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch07.py`](analyze_ch07.py) | Full 21-frame `.raw16` + `JPEG` analyzer generating `ch07-iso-sweep.csv`, `ch07-real-six-grid.csv`, `ch07-hw-isp-comparison.csv`, `ch07_a17_crops.npz`, `ch07_summary.json`, `CH07_REPORT.md`, and Figures 7-2 / 7-3. |
| [`capture_ch07.py`](capture_ch07.py) | Route A live Android Camera2 capture script (`7A` 10-frame `ISO 50` reference, `7B` equal-brightness `ISO 200–3200` sweep, `7C` hardware ISP `NR × Edge`). |
| [`../../data/captures/ch07_a17/`](../../data/captures/ch07_a17/) | Lightweight committed dataset (`ch07_a17_crops.npz`, CSV tables, `ch07_summary.json`, `CH07_REPORT.md`, `capabilities.json`, `capture_ledger.json`, `device_info.json`, `manifest_sha256.json`, `DRIVE_BACKUP.json`). |

## 3. How to Run Lab L07

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l07_colab.ipynb`](lab_l07_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_07/lab_l07_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–6 on the committed `ch07_a17` crops and synthetic tuning grid (CPU-only, no large download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The committed [`ch07_a17_crops.npz`](../../data/captures/ch07_a17/ch07_a17_crops.npz) crops and CSVs run every offline and real-RAW check immediately:

```bash
# 1. Run frozen Lab L07 six-grid sweep, paired bootstrap & real-RAW crop verification
PYTHONPATH=english python3 -m companion.chapter_07.run_lab_l07 --data english/data/captures/ch07_a17 --output /tmp/ch07-l07

# 2. Include reproducible Worked Example demos (WE 7-1, 7-4, 7-5, 7-7, 7-8, 7-11) and mse() checks
PYTHONPATH=english python3 -m companion.chapter_07.run_lab_l07 --data english/data/captures/ch07_a17 --output /tmp/ch07-l07 --demos

# 3. Run standalone module CLIs
PYTHONPATH=english python3 -m companion.chapter_07.iqa_tuning --output /tmp/ch07-iqa
PYTHONPATH=english python3 -m companion.chapter_07.evaluation --output /tmp/ch07-eval
```

### Option 2 — Full Route B (With 338.4 MB `.raw16` Archive from Google Drive)

To inspect all 21 full-resolution `RAW_SENSOR` + `JPEG` frames and regenerate CSVs, crops, and figures:

1. Download `ch07_a17_dataset.tar.gz` (`338.4 MB`, `354882631` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1PvYNK092Xu38bZ6nJcfi24ex5qJ0Khfq/view
   - Chapter folder: https://drive.google.com/drive/folders/16D_7MqZzAa0izyOmJItdeRCNe5IGld_7
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch07_a17_dataset.tar.gz
# Expected: c8dd091ae4a65e333ac7470abf36e5e515ddeedd082f89204cde207b9490d294
tar -xzf ~/Downloads/ch07_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_07.run_lab_l07 --data english/data/captures/ch07_a17 --output /tmp/ch07-l07
PYTHONPATH=english python3 -m companion.chapter_07.analyze_ch07 --data english/data/captures/ch07_a17 --figures english/figures-en/ch07
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect a Camera2 `FULL` or `LEVEL_3` Android phone via `adb` (with the shared capture APK built via `bash english/companion/common/build_apk.sh`):

```bash
PYTHONPATH=english python3 -m companion.chapter_07.capture_ch07 --serial <DEVICE_SERIAL> --install-apk --out english/data/captures/ch07_a17
PYTHONPATH=english python3 -m companion.chapter_07.analyze_ch07 --data english/data/captures/ch07_a17 --figures english/figures-en/ch07
```

## 4. Expected Results & What Each Number Teaches

### Frozen `CH07-L07-V1` Selection & Retained Validation Failures (`l07_synthetic.json`)

| Scene / Split | Setting | Reads `R` | Dark MSE (`≤0.001`) | Texture MSE (`≤0.009`) | Edge Exc (`≤0.06`) | Overall PSNR | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dev_a` (dev) | `s0_a0.0` | `0` | `0.001654` | `0.001514` | `0.110529` | `27.91 dB` | Infeasible (dark & exc) |
| `dev_a` (dev) | `s1_a0.0` | `41472` | `0.000235` | `0.008303` | `0.048800` | `24.44 dB` | **Selected (only dev-feasible)** |
| `dev_b` (dev) | `s1_a0.0` | `41472` | `0.000096` | `0.005434` | `0.032258` | `25.58 dB` | Pass |
| `val_a` (val) | `s1_a0.0` | `41472` | `0.000335` | **`0.014691`** | `0.049771` | `22.75 dB` | **FAIL (texture `1.63×`)** |
| `val_b` (val) | `s1_a0.0` | `41472` | `0.000449` | `0.008191` | **`0.064127`** | `24.15 dB` | **FAIL (edge exc `1.07×`)** |

*(Note: on dev mean `overall_mse` vs. `reads`, `pareto_nondominated_dev = ["s0_a0.0"]` because smoothing increases overall MSE while costing more reads, even though it satisfies the dark/edge constraints.)*

### Paired Bootstrap (`evaluation.py`) & Real Android 17 RAW (`ch07_a17_crops.npz`)

- **12-scene paired bootstrap (`Δ = raw − box3`):** Full image = **`+0.00174`** (`[+0.00146, +0.00199]`, `box3` helps); Edge ROI = **`−0.00874`** (`[−0.01092, −0.00664]`, `box3` hurts).
- **Real `ISO 3200` RAW crop (`run_lab_l07.py`):** `s1_a0.0` (**`54.85 dB`**) `>` raw `s0_a0.0` (`47.47 dB`) `>` `s0_a1.0` (`42.64 dB`).
- **Full-frame real report (`CH07_REPORT.md`):** Equal-brightness `ISO 200 → 3200` drops PSNR `53.83 → 47.98 → 44.84 → 41.59 dB`; shifting the `ISO 200` edge by `1 px` / `3 px` drops PSNR `46.99 → 46.48 → 44.62 dB`; hardware ISP `OFF → FAST → HQ` drops JPEG Laplacian variance **`10.7×`** (`7.50×10⁻⁴ → 0.70×10⁻⁴`) and cuts JPEG size **`2.45×`** (`3.68 → 1.50 MB`).

### Optional `--demos` Highlights

- **WE 7-1:** 9 regions `0.01 → 0.005`, 1 text `0.01 → 0.04` (`4×` worse) lowers overall MSE `0.01 → 0.0085`.
- **WE 7-4:** `A` and `B` tie at `MSE = 0.0100`, `PSNR = 20.00 dB` despite opposite error layouts.
- **WE 7-5:** 8-bit (`MSE = 11.25`) and `[0, 1]` (`MSE = 1.730e-4`) both yield `PSNR = 37.6193 dB`; wrong `MAX = 255` inflates `[0, 1]` PSNR by **`+48.13 dB`**.
- **WE 7-7 / 7-8:** `1`-px shift gives `MSE = 0.25`, `PSNR = 6.0206 dB`; `[0, 1, 0]` with `[1, 2, 1]/4` at index 0 gives **`0.50`** (mirror) vs. **`0.25`** (replicated edge).
- **WE 7-11:** `pareto_nondominated` returns `['A', 'B']` (`A` dominates `C`); `(err ≤ 0.009, t ≤ 3 ms)` leaves `[]` (empty feasible set kept empty).

## 5. Key Contract Checks & Pitfalls

1. **Do not confuse the two `3×3` filters:** `iqa_tuning.lowpass_3x3_mirror` uses `[1, 2, 1]/4` separable non-repeating mirror borders (`0.50`), whereas `evaluation.box3` uses a uniform `3×3` box with endpoint replication (`mode='edge'`).
2. **Never loosen frozen thresholds after seeing validation failures:** Retain both `val_a` (`texture_mse = 0.014691`) and `val_b` (`edge_excursion = 0.064127`) failures openly.
3. **Never compare raw `MAX = 255` PSNR against normalized `[0, 1]` data:** Mismatched `MAX` fabricates a `+48.13 dB` gain.
4. **Never treat CPU `median_ms` as mobile device latency:** Report theoretical read counts `R` and CPU timing strictly under their stated boundary.
