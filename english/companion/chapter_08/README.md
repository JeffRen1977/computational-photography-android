# Chapter 08 Companion Code & Lab L08

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_08/lab_l08_colab.ipynb)

**Lab L08: *Complementary Exposures, Fusion, and Motion Failures***

## 1. Purpose of Lab L08

Lab L08 verifies how multi-exposure HDR recovers shadows and highlights in the **linear radiance domain** while separating valid coverage, alignment sign, motion fallback, and tone-mapping chromaticity—validated on synthetic exposure pairs and real 12-bit Android Camera2 `RAW_SENSOR` captures (captured on an Android 17 phone, API 37).

It tests four core Chapter 8 concepts (Sections 8.1–8.6 & 8.8):

1. **Exposure Complementarity & Clipping Masking (Sections 8.1.1–8.2.2, Eq. 8-1, WE 8-1..8-3):** Apply range checks *before* dividing by exposure time `t_k`. On real `ch08_a17` RAW (`2–1024 ms` at `ISO 100`), a 6-exposure union raises valid coverage from `46.32%` (Auto-AE) to `92.14%` full-res (`92.27%` on the compact `192×256` crop), while unmasked fusion underestimates clipped highlights by `−42.99%`.
2. **Linear Radiance vs. Display Domain (Sections 8.2.5 & 8.3, Eq. 8-2, WE 8-4 & 8-7):** Keep linear normalized radiance (`/ms`) separate from unitless raw averages and display-encoded values, and verify inverse-variance precision weights (`1:4 → 0.056` vs. equal-weight `0.050`).
3. **Alignment Sign, Coverage & Motion Fallback (Section 8.4, WE 8-5, 8-6, 8-8):** Inverse-remap `output[y, x] = source[y + dy, x + dx]`, track valid overlap borders, and reject inconsistent pixels (`|ΔL| > τ`) back to the reference frame to remove ghosts (`48` moved-block pixels rejected in `hdr.py`, cutting motion RMSE by `>92%`).
4. **Tone Compression & Ratio Preservation (Section 8.5, Eq. 8-3, WE 8-9 & 8-10):** Contrast per-channel Reinhard `T(u) = u/(1+u)` (distorting `4:2:1` to `1.600:1.333:1` and bright real-RAW `R/G` by `9.1%`) against luminance-scaled Reinhard (keeping `4:2:1` pre-clip and `0.1%` real-RAW drift).

## 2. File Map

| Path | Role |
| --- | --- |
| [`hdr.py`](hdr.py) | Core T09 linear radiance fusion: `fuse()` (range mask `(0.005, 0.99)`, `L_k = y_k / t_k`, global alignment, motion rejection `τ = 0.02 /ms`, reference fallback), `display()` (`z/(z+0.05)` + sRGB), `generate()` (`24×32`, seed `609`, `σ = 0.002`), and `experiment()`. |
| [`registration.py`](registration.py) | Shared inverse-remapping (`remap`) and texture/margin-gated integer translation search (`estimate`). |
| [`motion.py`](motion.py) | T08 bidirectional consistency check (`bidirectional`) and `16×16` tile motion confidence (`tile_motion`) with periodic-ambiguity rejection. |
| [`run_lab_l08.py`](run_lab_l08.py) | Main Lab L08 offline verification harness: WE 8-2/8-3/8-9/8-10 assertions, `hdr`/`registration`/`motion` experiments, real `ch08_a17_hdr_bracket.npz` coverage check, and `--demos` for WE 8-1..8-10. |
| [`lab_l08_colab.ipynb`](lab_l08_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L08.1–L08.4, Worked Examples (`WE 8-1`–`8-10`), T09 HDR ablation, bidirectional tile motion, real 6-exposure bracket coverage, tone-map chromaticity drift, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch08.py`](analyze_ch08.py) | Full 14-frame `.raw16` + `JPEG` analyzer generating `ch08-bracket-coverage.csv`, `ch08_a17_hdr_bracket.npz`, `ch08_summary.json`, `CH08_REPORT.md`, and Figures 8-4/8-5; also provides `reinhard_per_channel` and `reinhard_luminance_preserving`. |
| [`capture_ch08.py`](capture_ch08.py) | Route A live Android Camera2 capture script for the 6-exposure manual bracket (`8A`) and Auto-AE reference (`8B`). |
| [`../../data/captures/ch08_a17/`](../../data/captures/ch08_a17/) | Committed lightweight dataset (`ch08_a17_hdr_bracket.npz`, `ch08-bracket-coverage.csv`, `ch08_summary.json`, `CH08_REPORT.md`, `DRIVE_BACKUP.json`, `capabilities.json`, `capture_ledger.json`). |

## 3. How to Run Lab L08

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l08_colab.ipynb`](lab_l08_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_08/lab_l08_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch08_a17` 6-exposure bracket and synthetic HDR tests (CPU-only, no large download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The compact `(6, 192, 256, 3)` linear RGB bracket ([`ch08_a17_hdr_bracket.npz`](../../data/captures/ch08_a17/ch08_a17_hdr_bracket.npz)) and summary tables are already committed:

```bash
# 1. Run the main Lab L08 verification harness
PYTHONPATH=english python3 -m companion.chapter_08.run_lab_l08 --data english/data/captures/ch08_a17 --output /tmp/ch08-l08

# 2. Include reproducible Worked Example demos (WE 8-1..8-10)
PYTHONPATH=english python3 -m companion.chapter_08.run_lab_l08 --data english/data/captures/ch08_a17 --output /tmp/ch08-l08 --demos

# 3. Run standalone modules (separate --output dirs so motion.py does not overwrite hdr.py's motion-inputs.npz)
PYTHONPATH=english python3 -m companion.chapter_08.hdr --output /tmp/ch08-hdr
PYTHONPATH=english python3 -m companion.chapter_08.registration --output /tmp/ch08-reg
PYTHONPATH=english python3 -m companion.chapter_08.motion --output /tmp/ch08-motion
```

### Option 2 — Full Route B (With 200.0 MB `.raw16` Archive from Google Drive)

1. Download `ch08_a17_dataset.tar.gz` (`200.0 MB`, `209,732,890` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1EDmS38_etMAIsVuIxIP82LpgKfU4NM7w/view
   - Chapter folder: https://drive.google.com/drive/folders/1-OqkNhPv6DWDDrbpSWFew2EM9qbQUF_t
2. Verify SHA-256, extract, and regenerate all CSVs, reports, and figures:

```bash
shasum -a 256 ~/Downloads/ch08_a17_dataset.tar.gz
# Expected: e4f54bbc3fb29fdfe8d68e2032228d1d33851719b617a7852bf4414f53eb831d
tar -xzf ~/Downloads/ch08_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_08.analyze_ch08 --data english/data/captures/ch08_a17 --figures english/figures-en/ch08
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Mount a Camera2 `FULL` or `LEVEL_3` Android phone facing a stationary high-dynamic-range scene (e.g., bright window and dark indoor shadows), connect via `adb`, and run into a new output directory so the committed archive is untouched:

```bash
PYTHONPATH=english python3 -m companion.chapter_08.capture_ch08 --serial <DEVICE_SERIAL> --out english/data/captures/ch08_live
PYTHONPATH=english python3 -m companion.chapter_08.analyze_ch08 --data english/data/captures/ch08_live --figures english/figures-en/ch08
```

## 4. Expected Results & What Each Number Teaches

### Synthetic T09 Fusion Ablation (`hdr.py`, `24×32`, `2/8 ms`, seed `609`, `σ = 0.002`)

| Scene | Method | Linear Radiance RMSE (`/ms`) | Encoded Display RMSE | Valid Fraction | Rejected Samples | Est. Shift `(dx, dy)` |
| --- | --- | ---: | ---: | :---: | ---: | :---: |
| `static` | `direct` | `0.014769` | `0.013113` | `1.00` | `0` | `(0, 0)` |
| `static` | `aligned` | `0.000987` | `0.002996` | `1.00` | `0` | `(2, 0)` |
| `static` | `fallback` | `0.000987` | `0.002996` | `1.00` | `0` | `(2, 0)` |
| `motion` | `direct` | `0.019768` | `0.017288` | `1.00` | `0` | `(0, 0)` |
| `motion` | `aligned` | `0.014062` | `0.012592` | `1.00` | `0` | `(2, 0)` |
| `motion` | `fallback` | **`0.000988`** | **`0.003005`** | `1.00` | **`48`** | `(2, 0)` |

- **Why `fallback` slashes motion RMSE `14.2×` (`0.014062 → 0.000988`):** Global alignment fixes the shifted background, but only per-pixel rejection drops the `6×8 = 48` moving-block pixels back to the reference frame.
- **All-clipped safety check:** Feeding two saturated `1.0` frames produces `valid_pixels = 0` (`display_fallback_only = true`).
- **Tile motion (`motion.py`):** Global bidirectional check flags failure (`score = 0.116 > 0.04`); the `16×16` random-noise tile at `[32, 16]` fails (`score = 0.291`), and the periodic grating fails ambiguity gating.

### Real Android 17 Phone Highlights (`ch08_a17`, `CH08_REPORT.md`)

- **Coverage:** Auto-AE (`11.093 ms / ISO 251`) keeps `46.32%` valid (`51.52%` dark, `2.17%` clipped); the 6-exposure union raises valid coverage to **`92.14%`** full-res (**`92.27%`** on the compact `192×256` crop in `run_lab_l08.py`).
- **Linearity & clipping:** Bright highlight `y/t` stays flat across `2–32 ms` (`0.01982 → 0.01997 /ms`, `<0.8%` drift) until `128 ms` clips (`0.00781 /ms`, `−60.9%`). Unmasked 6-exposure averaging underestimates highlights by **`−42.99%`**.
- **Shadow noise & span:** Merging `32–512 ms` reduces dark-ROI `σ_L` by `+8.60 dB` (equal weights) vs. **`+13.98 dB`** (precision weights). Consecutive `2 ms → 8 ms` frames collect `10 ms` of light yet span **`127.3 ms`** in `SENSOR_TIMESTAMP` (`4153.5 ms` across all 6 exposures).
- **Real-RAW motion ablation (`32/128 ms`):** Linear RMSE drops `0.010641` (`direct`) → `0.007096` (`aligned`, `dx = 2`) → **`0.002180`** (`fallback`, `291` rejected pixels).
- **Tone-map chromaticity (`u ∈ [4, 8)`):** Per-channel Reinhard drifts `R/G` by **`9.13%`**, vs. **`0.12%`** for luminance-preserving Reinhard.

### Optional `--demos` Highlights

- **Demo A (WE 8-1..8-3):** Masked `fuse()` on `0.4/1.0` returns `0.2000 /ms` (`count = 1`) vs. naive unmasked `0.1625 /ms` (`−18.75%`).
- **Demo B (WE 8-4):** `1:4` precision ratio → weights `[0.2, 0.8]`, weighted mean `0.056` vs. equal `0.050`, fused variance `0.00008`.
- **Demo C (WE 8-5, 8-6):** `remap(src, +2, 0)` restores impulse to `x = 10`; wrong `-2` moves it to `x = 14`; width-10 valid range is `x = 0..7` (`8/10`).
- **Demo D (WE 8-7):** `0.1/0.4` yields `0.050 /ms` (linear), `0.250` (unitless raw avg), `0.505` (gamma `1/2.2` avg), and `0.735` (`hdr.display`).
- **Demo E (WE 8-8..8-10):** Inconsistent pixel falls back to `0.050 /ms` (`count = 1, rejected = 1`); `RGB=(4,2,1)` shifts to `1.600:1.333:1` (per-channel) vs. `4.000:2.000:1` (`R = 1.193`, unclipped luminance-scaled).

## 5. Key Contract Checks & Pitfalls

1. **Keep the two L08 protocols separate:** `hdr.py` uses valid range `(0.005, 0.99)`, `τ = 0.02 /ms`, `z/(z+0.05) + sRGB`, and `24×32` scenes (`σ = 0.002`), whereas the classroom `CH08-L08-V1` spec uses `(0.02, 0.99)`, `τ = 0.025 /ms`, power `1/2.2`, and `24×40` scenes (`σ = 0.006`). Never mix their metrics in one table.
2. **Avoid overwriting `motion-inputs.npz`:** Both `hdr.py` and `motion.py` write `motion-inputs.npz`; pass separate `--output` directories when inspecting both standalone outputs.
3. **Never divide before masking saturation:** Clipped `1.0` loses its saturation flag after dividing by `t_k`, silently biasing highlights low.
4. **Always score linear radiance and display RMSE separately:** Never subtract a display-domain value from linear `L` or compute metrics from 8-bit display copies.
