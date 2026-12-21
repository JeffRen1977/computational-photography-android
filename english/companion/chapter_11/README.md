# Chapter 11 Companion Code & Lab L11

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_11/lab_l11_colab.ipynb)

**Lab L11: *Masks, Layering, and Boundary Temporal Behavior***

## 1. Purpose of Lab L11

Lab L11 teaches why portrait background blur must separate **foreground/background layers**, **coverage (`α`)**, **metric depth**, and **temporal state**—validated on both deterministic linear-RGB arrays and real `f/1.68` Android 17 phone (API 37) captures.

It verifies four core Chapter 11 concepts on real data (Sections 11.2–11.6, Eqs. 11-1–11-4):

1. **Linear Compositing & Class vs. Alpha (Section 11.2, Eq. 11-1, Worked Examples 11-2 & 11-3):** Blend linear RGB channels (`F = (0.8, 0.2, 0.1)`, `B = (0.1, 0.3, 0.9)`, `α = 0.25` → `(0.275, 0.275, 0.7)`), confirm endpoints `α = 0 → B` and `α = 1 → F`, and show why a binary class mask leaks background tint along soft hair edges.
2. **Inverse-Depth Radius Mapping & Real Optical DoF (Sections 11.3 & 11.6.6, Eq. 11-2, Worked Examples 11-4–11-6 & 11-13):** Compute `r(z) = min(r_max, κ · |1/z − 1/z_f|)` with the L11 hand rule (`z_f = 2 m`, `κ = 12 px·m`, `r_max = 8 px`) and compare against a real 8-diopter manual `LENS_FOCUS_DISTANCE` sweep (`0.256 D → 5.486 D`) where near plush bat, middle chart, and far whiteboard swap sharpness cleanly (`69.8×`, `134.5×`, and `26.1×`).
3. **Layered Normalized Blur & Empty-Support Fallback (Section 11.4, Eq. 11-3, Worked Examples 11-7–11-9):** Show why blur-then-mask drags foreground red/brown color into background boundary pixels, while normalized background-weighted blur (`1 − α`) prevents bleed on hard edges—both on the T12 synthetic strip (`0.1773 → ~0.0` RMSE) and on real Android 17 plush-bat layers (`0.0828 → 0.0667` MAE in the compact `r = 4` offline check; `-15.5% → -3.82%` luminance drop at full resolution `r = 7`)—and explicitly flag `den == 0` foreground interiors (`82.0%` of bat pixels).
4. **Causal Temporal Smoothing & Lag (Section 11.5, Eq. 11-4, Worked Examples 11-10–11-12):** Quantify how causal filtering cuts static mask jitter (`0.125 → 0.0186` at `k = 0.25` in T12; `0.2137 → 0.0751` at `β = 0.5` and `0.0323` at `β = 0.25` on the 7-frame real sequence) while delaying step responses (`0.5, 0.75, 0.875`) and lagging a 1 px/frame moving centroid (`0, −0.5, −0.75, −0.875 → −1.0 px`).

## 2. File Map

| Path | Role |
| --- | --- |
| [`portrait.py`](portrait.py) | Core Chapter 11 primitives: `masked_blur` (Eq. 11-3, zero-padded support with explicit `den == 0` fallback), `render` (two-layer composite), `smooth_alpha` (Eq. 11-4 causal IIR), `radius_from_depth` / `render_depth` (Eq. 11-2 inverse-depth rule + `np.rint` buckets + invalid-depth sharp fallback), and `experiment` (T12 24×32 baseline writing `portrait.json`, `naive.png`, `layered.png`). |
| [`run_lab_l11.py`](run_lab_l11.py) | Offline Lab L11 verification harness: checks Worked Examples 11-2, 11-4, 11-5, 11-7, 11-8, 11-10, 11-11, runs `portrait.experiment`, validates real Android 17 `ch11_a17_bokeh_layers.npz` boundary MAE, and provides `--demos` for Worked Examples 11-2–11-12. |
| [`lab_l11_colab.ipynb`](lab_l11_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L11.1–L11.8, linear compositing, inverse-depth radius rule, real `f/1.68` focus sweep, Eq. (11-3) layered bokeh vs. naive bleed, temporal smoothing, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch11.py`](analyze_ch11.py) | Full-archive analyzer generating `ch11-focus-sweep.csv`, `ch11_a17_bokeh_layers.npz`, `ch11_summary.json`, `CH11_REPORT.md`, and verification figures (Figures 11-7 & 11-8). |
| [`capture_ch11.py`](capture_ch11.py) | Route A live Android Camera2 capture harness (`11A` manual diopter sweep, `11B` simultaneous Wide+Ultrawide stereo pairs, `11C` 7-frame stationary sequence). |
| [`../../data/captures/ch11_a17/`](../../data/captures/ch11_a17/) | Lightweight committed dataset (`ch11-focus-sweep.csv`, `ch11_a17_bokeh_layers.npz`, `ch11_summary.json`, `CH11_REPORT.md`, `capabilities.json`, `capture_ledger.json`, `manifest_sha256.json`, and `DRIVE_BACKUP.json`). |

*Note:* `portrait.py` imports `encode_srgb` from `companion.chapter_03.isp` (no `isp.py` lives inside `chapter_11/`).

## 3. How to Run Lab L11

Run all commands from the repository root (`PYTHONPATH=english` is required for module imports).

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l11_colab.ipynb`](lab_l11_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_11/lab_l11_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–4 on the real `ch11_a17` bokeh layers and focus-sweep table (CPU-only, zero extra installs, no archive download required).

### Option 1 — Instant Offline Run (No Large Download Needed)

The compact linear-RGB bokeh layers ([`ch11_a17_bokeh_layers.npz`](../../data/captures/ch11_a17/ch11_a17_bokeh_layers.npz)) and focus-sweep CSV ([`ch11-focus-sweep.csv`](../../data/captures/ch11_a17/ch11-focus-sweep.csv)) are already committed:

```bash
# 1. Run end-to-end offline Lab L11 verification (hand checks, T12 & real Android 17 layers)
PYTHONPATH=english python3 -m companion.chapter_11.run_lab_l11 --data english/data/captures/ch11_a17 --output /tmp/ch11-l11

# 2. Include reproducible Worked Example demos (WE 11-2..11-12)
PYTHONPATH=english python3 -m companion.chapter_11.run_lab_l11 --data english/data/captures/ch11_a17 --output /tmp/ch11-l11 --demos

# 3. Run standalone T12 portrait renderer & temporal flicker check
PYTHONPATH=english python3 -m companion.chapter_11.portrait --output /tmp/ch11-portrait
```

### Option 2 — Full Route B (With 50.0 MB Archive from Google Drive)

To re-run `analyze_ch11.py` from the full `11A`/`11B`/`11C` capture archive and regenerate all CSVs, reports, and figures:

1. Download `ch11_a17_dataset.tar.gz` (`50.0 MB`, `52,375,681` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1YaC0GozKAVgGm-jMImssuopa-DSaGpng/view
   - Chapter folder: https://drive.google.com/drive/folders/1Wrgoc89V_sH9aS1w6jiGMRSAHu7yX0q7
2. Verify SHA-256, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch11_a17_dataset.tar.gz
# Expected: b5989b94a18c6a6486df85859415fe89464243583c39a41910b1ebf305ffa71b
tar -xzf ~/Downloads/ch11_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_11.analyze_ch11 --data english/data/captures/ch11_a17 --figures english/figures-en/ch11
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect a Camera2 manual-focus Android phone (API 37 or compatible `FULL`/`LEVEL_3` device) via `adb` facing a three-plane high-contrast scene (near object, mid focus chart, far background) and run:

```bash
PYTHONPATH=english python3 -m companion.chapter_11.capture_ch11 --serial <DEVICE_SERIAL> --out english/data/captures/ch11_live
PYTHONPATH=english python3 -m companion.chapter_11.analyze_ch11 --data english/data/captures/ch11_live --figures english/figures-en/ch11
```

## 4. Expected Results & What Each Number Teaches

### Offline `run_lab_l11.py` & `portrait.py` Results

| Check | Metric | Verified Output | Takeaway |
| --- | --- | --- | --- |
| T12 synthetic strip (`24×32`, `r = 3`) | Boundary RMSE (naive → layered) | `0.1773 → 1.62e-16` | Excluding `α = 1` from background weights eliminates hard-edge bleed completely. |
| T12 static mask jitter (`12` frames, `k = 0.25`) | Mean `|Δα|` (raw → smoothed) | `0.125 → 0.01858` | Causal smoothing cuts stationary flicker `6.7×`, at the cost of transient lag. |
| T12 depth buckets (`z_f = 1 m`, `κ = 8`, `cap = 6`) | `z = 3 m` radius / valid fraction | `5.3333 px` / `0.99870` | Invalid pixel `depth[0, 0] = 0 m` keeps sharp fallback and stays `False` in `valid`. |
| Compact real `ch11_a17_bokeh_layers.npz` (`r = 4`, 4-px band) | White-chart MAE vs. `f/1.68` ref | `0.0667` (layered) vs. `0.0828` (naive) | Layering preserves bright chart luminance against the dark foreground bat. |

### Full-Resolution Real-Device Optical DoF & Halo Summary (`ch11_summary.json`)

- **8-diopter `f/1.68` optical role-swap (`ch11-focus-sweep.csv`):**
  - Near plush bat (`~0.22 m`): peaks at `4.519 D` (`48.84×10⁻⁴`) vs. `0.70×10⁻⁴` at `0.256 D` (**`69.8×`**).
  - Mid focus chart (`~0.33 m`): peaks at `3.002 D` (`208.46×10⁻⁴`) vs. `1.55×10⁻⁴` at `0.256 D` (**`134.5×`**).
  - Far office whiteboard (`~3.91 m`): peaks at `0.256 D` (`25.53×10⁻⁴`) vs. `0.98×10⁻⁴` at `4.519 D` (**`26.1×`**).
- **Real foreground color-bleed halo (`r = 7 px`, 6-px band):** Naive blur-then-mask drops chart luminance by **`-15.5%`** (`MAE = 0.0909`), while Eq. (11-3) layered blur cuts the drop to **`-3.82%`** (`MAE = 0.0654`). Inside the bat interior, **`32,960` px (`82.0%` of foreground)** hit `den == 0`.
- **7-frame temporal alpha smoothing (`11C`):** Static soft-edge jitter drops **`0.2137 → 0.0751` (`β = 0.5`) → `0.0323` (`β = 0.25`)**, with moving-centroid lag reaching **`-0.9844 px`** (`β = 0.5`) and **`-2.4661 px`** (`β = 0.25`).
- **Dual-physical stereo (`11B`):** Wide+Ultrawide timestamp skews are **`[-0.653, -0.855, -3.911] ms`**.

### Optional `--demos` Highlights

- **Demo A (WE 11-2/11-3):** `I = [0.275, 0.275, 0.7]`; setting cloth `α = 1.0 → 0.3` shifts color by `MAE = 0.373`, while forcing hair `α = 0.3 → 1.0` bakes in mixed color `[0.31, 0.27, 0.66]`.
- **Demo B (WE 11-4/11-5/11-6):** `z = [1, 2, 4, 0.5, 0] m` → `r = [6.0, 0.0, 3.0, 8.0, None] px` (uncapped `0.5 m` = `18.0 px`); moving `z_f → 4 m` flips `[1, 2, 4] m` to `[8.0, 3.0, 0.0] px`; half-scale continuous `r = 3 → 1.5 px`.
- **Demo C (WE 11-7/11-8):** Background `col = 2` turns `[0.3333, 0.0, 0.6667]` (purple leak) under naive blur vs. `[0.0, 0.0, 1.0]` under layered blur; foreground `col = 0` flags `empty background support = True` and falls back to `[1.0, 0.0, 0.0]`.
- **Demo D (WE 11-10/11-11):** `β = 0.5` step `0 → 1` produces `[0.5, 0.75, 0.875]`; moving-centroid lag produces `[0.0, -0.5, -0.75, -0.875] → -1.0 px`.
- **Demo E (WE 11-12):** A `5%` band with `MAE = 0.10` yields global `MAE = 0.005`, yet violates a `0.02` boundary limit by **`5.0×`**.

## 5. Key Contract Checks & Pitfalls

1. **Always flag empty background support (`den == 0`):** Adding `ε` to the denominator of Eq. (11-3) divides `0 / ε = 0`, inventing a black background instead of falling back to the observed pixel.
2. **State the padding rule up front:** `portrait.py` zero-pads numerator and denominator together, whereas the L11 hand rule uses endpoint replication—interiors agree, but borders differ.
3. **Never substitute a different `z_f`, `κ`, or `r_max` silently:** `portrait.py` defaults to `(1 m, 8 px·m, 6 px)`, whereas the L11 hand examples use `(2 m, 12 px·m, 8 px)`.
4. **Always evaluate in linear RGB with a fixed boundary band:** Whole-image averages bury visible hair/edge halos, and sRGB gamma values misrepresent physical light mixing.
