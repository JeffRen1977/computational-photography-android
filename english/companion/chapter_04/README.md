# Chapter 04 Companion Code & Lab L04

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_04/lab_l04_colab.ipynb)

**Lab L04: *Real-Device CDAF Search, Dual-Depth ROI, and VCM Timing Diagnosis***

## 1. Purpose of Lab L04

Lab L04 teaches how to treat smartphone autofocus (AF) as a **closed control loop**—observe, decide, command the lens, wait for it to settle, and observe again—validated on real 12-bit Android Camera2 `RAW_SENSOR` captures (captured on an Android 17 phone, API 37).

It verifies four core Chapter 4 concepts on real data (Sections 4.1–4.6 & 4.8):

1. **Fixed-Domain Sharpness Scoring & Confounders (Section 4.1, Eqs. 4-1 & 4-2):** Compute gradient-energy focus scores on linear `GBRG` `Gb` pixels (black `256`, white `4095`, `W = 3839 DN`) with verified boundary rules (`3×3` constant `= 0.0`, `3×3` step `= 0.25`, `2×3` step `= 2/7`), and compare against hardware-sharpened JPEG where sharpening inflates absolute scores `2.5×` (`4.609` → `11.620`).
2. **CDAF Search Trade-offs & Target Error (Section 4.2, Eq. 4-7):** Compare `full_scan` (14 settled positions) against `coarse_to_fine` (10 settled positions, **29% fewer**), reporting `search_observations`, `confirmation_observations`, `distinct_positions`, parabolic vertex, and Equation (4-7) error `e(p, S) = min_{q ∈ S} |p - q|` (always **`null`**, never `0.0`, whenever `state != LOCKED`).
3. **Dual-Depth ROI Competition & Weak-Texture Rejection (Sections 4.1.3 & 4.5):** Show that the chosen ROI defines the focus target (`2.90 D` chart vs. `4.94 D` foreground object vs. `2.79 D` hardware Auto-AF) and that **relative separability** `(max - min) / max`—not absolute peak magnitude—separates a real lock (`near_obj_raw`: peak `0.437`, `sep = 0.732`, `LOCKED`) from weak texture (`white_raw`: peak `0.435`, `sep = 0.198`, `INSUFFICIENT_EVIDENCE`).
4. **VCM Settling Delay & Frame Attribution (Section 4.4, Worked Example 4-9):** Audit real Camera2 `LENS_STATE` gating (rejecting `42` `MOVING` frames out of `56` sweep frames) and trace the `9.49 D → 3.00 D → 9.49 D` step response showing that returned `LENS_FOCUS_DISTANCE` echoes the command immediately while the optics lag by **2 full frames** (~400 ms at 200 ms/frame).

## 2. File Map

| Path | Role |
| --- | --- |
| [`autofocus.py`](autofocus.py) | Core Chapter 4 primitives: `focus_score` (Eq. 4-2), `parabolic_vertex` (non-uniform 3-point fit), `separability_ratio`, `full_scan`, `coarse_to_fine` (with optional `fallback=True`), `filter_settled_frames`, `focus_error_to_set` (Eq. 4-7), and `run_focus_score_unit_checks`. |
| [`run_lab_l04.py`](run_lab_l04.py) | Main Lab L04 evaluation harness: Eq. (4-2) unit checks, optional `.raw16` pixel spot-check against `af-sweep.csv`, dual-depth & weak-texture CDAF comparison with Eq. (4-7), `f01` frame-attribution bug audit, F57–F65 VCM step-response trace, and `--demos` for Worked Examples 4-1..4-8, 4-12, and `parabolic_vertex` (Section 4.6.5 / Lab L04.2). |
| [`lab_l04_colab.ipynb`](lab_l04_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through dual-depth CDAF curves, separability vs. peak magnitude, 2-frame VCM optical lag, bimodal fallback, delayed-loop stability (`control.py`), and Guiding Questions (`Q1`–`Q4`). |
| [`control.py`](control.py) | Optional extension bridging Chapter 4 AF settling delay to Chapter 5 AE control: simulates a delayed log-exposure loop (`delay = 2`) contrasting damped (`k = 0.35`), aggressive (`k = 1.0`), and infeasible-limit behavior. |
| [`analyze_ch04.py`](analyze_ch04.py) | Full 65-frame `.raw16` + `JPEG` analyzer generating `af-sweep.csv`, `vcm-step-response.csv`, `ch04_summary.json`, `CH04_REPORT.md`, and verification figures. |
| [`capture_ch04.py`](capture_ch04.py) | Route A live Android Camera2 capture script (requires the shared capture APK). |
| [`../../data/captures/ch04_a17/`](../../data/captures/ch04_a17/) | Lightweight committed dataset (`af-sweep.csv`, `vcm-step-response.csv`, `ch04_summary.json`, `CH04_REPORT.md`, `capabilities.json`, `capture_ledger.json`, and plots). |

## 3. How to Run Lab L04

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l04_colab.ipynb`](lab_l04_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_04/lab_l04_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–6 on the committed `ch04_a17` CSVs (CPU-only, no 1.10 GB `.raw16` download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The measured sweep and VCM trace CSVs ([`af-sweep.csv`](../../data/captures/ch04_a17/af-sweep.csv), [`vcm-step-response.csv`](../../data/captures/ch04_a17/vcm-step-response.csv)) are already committed in the repository:

```bash
# 1. Run the main Lab L04 evaluation harness
python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17

# 2. Include reproducible Worked Example demos (WE 4-1..4-8, 4-12) and parabolic_vertex check
python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17 --demos

# 3. Run standalone module self-checks & optional delayed-loop simulation
PYTHONPATH=english python3 -m companion.chapter_04.autofocus --output /tmp/ch04-af
PYTHONPATH=english python3 -m companion.chapter_04.control --output /tmp/ch04-control
```

### Option 2 — Full Route B (With 1.10 GB `.raw16` Archive from Google Drive)

When the `.raw16` frames are extracted, `run_lab_l04.py` automatically runs a live pixel spot-check recomputing Eq. (4-2) on peak frames `F29` (`3.00 D`) and `F45` (`5.00 D`) to verify exact parity (`max|Δ| < 1e-4`) with `af-sweep.csv`, and you can re-run `analyze_ch04.py` to regenerate all CSVs and plots:

1. Download `ch04_a17_dataset.tar.gz` (`1.10 GB`) from Google Drive:
   - Archive: https://drive.google.com/file/d/1vfXHsMEJQoJLHnkCBcLIj98QHxF7E4e8/view
   - Chapter folder: https://drive.google.com/drive/folders/1_smNEBoFP_8A9ZtL7O3wGjcmerwVuPqC
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch04_a17_dataset.tar.gz
# Expected: d8549c1d07ac34b05f34ddfcfc9a1a73d8fe86231c936930891a74923f44d5cd
tar -xzf ~/Downloads/ch04_a17_dataset.tar.gz -C english/data/captures/
python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17
python3 english/companion/chapter_04/analyze_ch04.py
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Mount a Camera2 `FULL` or `LEVEL_3` manual-focus Android phone facing a stationary dual-depth scene (high-contrast chart, closer desk object, and uniform white patch), connect via `adb`, and run:

```bash
python3 english/companion/chapter_04/capture_ch04.py --serial <DEVICE_SERIAL> --out english/data/captures/ch04_mydevice
python3 english/companion/chapter_04/analyze_ch04.py --data-dir english/data/captures/ch04_mydevice
python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_mydevice
```

Always capture into a new folder: `capture_ch04.py` and `analyze_ch04.py` default to `ch04_a17` and would overwrite the archived book dataset. For any folder other than `ch04_a17`, `analyze_ch04.py` writes its figures into that folder instead of `english/figures-en/ch04/` (override with `--fig-dir`). Your phone gives numbers different from the `ch04_a17` values below.

## 4. Expected Results & What Each Number Teaches

### Dual-Depth & Weak-Texture CDAF Search (`14` Settled Diopters, `sep_threshold = 0.55`)

| ROI / Stream | Target `S` (D) | Strategy | Obs / Confirm / Distinct | Peak / Vertex (D) | Score (×10⁴) | Separability | State | `e(p, S)` (Eq. 4-7) |
| --- | :---: | --- | :---: | :---: | ---: | ---: | --- | :---: |
| `crosshair_raw` | `2.50–3.50` | Full / Coarse | `14 / 1 / 14` · `10 / 1 / 10` | `3.00 / 2.90` | `4.609` | `0.910` | `LOCKED` | `0.00 D` |
| `near_obj_raw` | `4.50–5.50` | Full / Coarse | `14 / 1 / 14` · `10 / 1 / 10` | `5.00 / 4.94` | **`0.437`** | **`0.732`** | **`LOCKED`** | `0.00 D` |
| `white_raw` | `2.50–3.50` | Full / Coarse | `14 / 0 / 14` · `10 / 0 / 10` | `3.00 / 2.90` | **`0.435`** | **`0.198`** | **`INSUFFICIENT_EVIDENCE`** | **`null`** |
| `crosshair_jpeg` | `2.50–3.50` | Full / Coarse | `14 / 1 / 14` · `10 / 1 / 10` | `3.00 / 2.96` | `11.620` | `0.992` | `LOCKED` | `0.00 D` |

- **Why `0.437` locks while `0.435` is rejected:** Absolute peaks differ by `<0.5%`, yet relative separability differs nearly `4×` (`0.732` vs. `0.198`). Never compare raw gradient magnitude across different ROIs.
- **Why hardware Auto-AF locked at `2.79 D`:** The printed chart produces `10.5×` higher gradient energy than the closer desk object, matching the chart vertex (`2.90 D`) within `0.11 D`.

### VCM Actuator Settling Gate & Attribution Bug (`ch04_a17`)

- **Gate audit:** Out of `56` `4B_` sweep frames (`14 × 4`), `filter_settled_frames` rejects `42` `LENS_STATE = 1` (`MOVING`) frames and keeps `14` settled `LENS_STATE = 0` (`STATIONARY`) frames.
- **Attribution bug:** Pairing the first `MOVING` frame (`f01`) with `requested_diopters` shifts `crosshair_raw` from `3.00 D` → **`0.00 D`** (stale Auto-AF optics) and `near_obj_raw` from `5.00 D` → **`6.00 D`** (`+1.00 D` error).
- **Step response (`9.49 D → 3.00 D`, `F57`–`F61`):** `F58` and `F59` already echo `actual_diopters = 3.00 D` while crosshair score stays at the old `9.49 D` value (`0.415`, `0.419`). The lens arrives at `F60` with `+4.0%` overshoot (`5.008`, still `LENS_STATE = 1`) and settles at `F61` (`4.813`, `LENS_STATE = 0`).

### Optional `--demos` Highlights

- **Demo A (Eq. 4-1 confounders):** `[0,0,1]` → `0.50000`, `[0,0.5,1]` → `0.25000`, `[0.4,0.6,0.4]` → `0.04000`, `[0,-0.25,1.25]` → `1.15625`, `[0,0,2]` (`2×` exposure) → `2.00000` (`4×`).
- **Demo B (Table 4-1 & bimodal fallback):** On the double-peak curve (`S = [1.0]`), `coarse_to_fine` stops at `p = 4` (`e = 3.0 step`), while `fallback=True` reuses cached reads (`9` total obs) and recovers `p = 1` (`e = 0.0 step`). On the plateau, `coarse_to_fine` queries `6` points (endpoint `0` has only neighbor `1`), and both return `INSUFFICIENT_EVIDENCE` with `e = null`.
- **Demo C (PDAF WE 4-7 / 4-8):** Eq. (4-4) SAD matching over `W = {2, 3, 4, 5}` yields `[6, 5, 3, 0]` → disparity `d = +2 px`. With calibrated DCC slope `a = −2.0 steps/px` (Eq. 4-5, `Δp = a·d + b`), `b = 0 → Δp = −4.0 → p_next = 4.0` (`±1` step `[3, 5]`); `b = +2 → Δp = −2.0 → p_next = 6.0` (omitting `b` overshoots by `2.0` steps); `d = +6` clamps raw `−2.0` to `0.0`.
- **Demo D (`parabolic_vertex`, Section 4.6.5 / Lab L04.2):** `(3, 16), (4, 25), (5, 18) → vertex = 4.0625` (rounded candidate `4`).

## 5. Key Contract Checks & Pitfalls

1. **All three Eq. (4-2) unit checks must pass before trusting real data:** `3×3` constant `= 0.0`, `3×3` step `= 0.25`, and `2×3` step `= 2/7`.
2. **Report `null`, never `0.0`, on `INSUFFICIENT_EVIDENCE`:** An accidental peak on a flat patch (like `white_raw` hitting `3.00 D` by chance) is not a valid focus lock.
3. **Do not trust `actual_diopters == requested_diopters` alone:** On the Android 17 phone, `LENS_FOCUS_DISTANCE` echoes the new command **2 frames before** the optics move; always gate on `LENS_STATE == 0` (`STATIONARY`) as well.
4. **Always compare fixed ROI + fixed domain:** Hardware-sharpened JPEG inflates absolute scale (`2.5×`) without adding optical detail.
