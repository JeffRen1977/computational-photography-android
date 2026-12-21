# Chapter 05 Companion Code & Lab L05

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_05/lab_l05_colab.ipynb)

**Lab L05: *Real-Device AE Metering, Allocation, and Constrained Closed-Loop Control***

## 1. Purpose of Lab L05

Lab L05 turns smartphone auto-exposure (AE) into an auditable **constrained control loop**—measure in a linear domain, allocate exposure time and gain within motion/hardware limits, account for pipeline delay, and report infeasibility openly—validated on 28 real 12-bit Android Camera2 `RAW_SENSOR` + `JPEG` captures (captured on an Android 17 phone, API 37).

It verifies four core Chapter 5 concepts on real data (Sections 5.1–5.6):

1. **Metering Domain Linearity & Clipping (Section 5.1, Worked Examples 5-1 & 5-3):** Verify that doubling exposure (`20 ms → 40 ms` at ISO 100) doubles unclipped linear `GBRG` RAW ROIs (`dark_raw = 2.004×`, `white_raw = 2.008×`), whereas clipped full-frame RAW scales only `1.566×` and tone-mapped hardware JPEG scales `1.167×`.
2. **Equal Exposure Product Allocation & Timing Floor (Sections 5.2–5.3, Worked Examples 5-4 & 5-6):** Compare three `E = 4000 ms·ISO` splits (`40 ms / ISO 100`, `10 ms / ISO 400`, `5 ms / ISO 800`) across full-frame brightness, `SENSOR_FRAME_DURATION` (33.3 ms / 30 fps floor), and white-patch spatial noise `σ` (`31.46 → 43.76 → 54.01 DN`).
3. **Delayed Closed-Loop Control & Request-Baseline Bug (Section 5.4, Table 5-2, Worked Examples 5-8–5-10):** Drive a 40-frame `delay = 2` loop with the real measured radiances (`4×` darkening step at frame 8), contrasting smoothed `β = 0.5` (`confirm F25`), direct `β = 1.0` (`confirm F13`), and the buggy `request_base_bug=True` controller (`confirm None`, `185.9%` overshoot).
4. **Backlight Infeasibility & AE Lock Contract (Sections 5.5.4 & 5.6, Worked Examples 5-7 & 5-13):** Audit `CONTROL_AE_LOCK` (`AE_STATE: 1 → 3`, `LOCK: 0 → 1`) and `SENSOR_EXPOSURE_TIME` (`16.65 ms`) vs. `SENSOR_FRAME_DURATION` (`33.33 ms`), then compare unconstrained vs. `highlight_cap=True` control on the real `5.07×` white/dark radiance ratio (`96.9%` clipping vs. `35.51%` residual subject error).

## 2. File Map

| Path | Role |
| --- | --- |
| [`ae_control.py`](ae_control.py) | Core Chapter 5 primitives: `allocate_time_priority`, `propose_exposure` (log-domain smoothed update), `simulate_ae_loop` (Table 5-2 metrics, optional `request_base_bug` and `highlight_cap`), and standalone `experiment()` CLI. |
| [`run_lab_l05.py`](run_lab_l05.py) | Main Lab L05 evaluation harness: Camera2 AE-lock check, linear RAW vs. JPEG `2×` metering ratio, equal-product `E = 4000 ms·ISO` allocation table, Table 5-2 delayed closed-loop runs, time-priority assertion, and `--demos` for Worked Examples 5-1, 5-3, 5-6, 5-8, and 5-10. |
| [`lab_l05_colab.ipynb`](lab_l05_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook covering AE metering linearity, equal-product allocation, delayed closed-loop Table 5-2 dynamics (`request_base_bug`), backlight infeasibility, 120 Hz flicker ripple, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch05.py`](analyze_ch05.py) | Full 28-frame `.raw16` + `JPEG` analyzer regenerating `ae-sweep.csv`, `ch05_summary.json`, `CH05_REPORT.md`, `manifest_sha256.json`, and `ch05_ae_*_a17.png` (including 120 Hz mains flicker row-ratio ripple). |
| [`capture_ch05.py`](capture_ch05.py) | Route A live Android Camera2 capture script (`5A` lock, `5B` 1–250 ms sweep, `5C` equal product, `5D` flicker, `5E` 10 → 60 ms step). |
| [`../../data/captures/ch05_a17/`](../../data/captures/ch05_a17/) | Lightweight committed dataset (`ae-sweep.csv`, `ch05_summary.json`, `CH05_REPORT.md`, `capabilities.json`, `capture_ledger.json`, `device_info.json`, `manifest_sha256.json`, `DRIVE_BACKUP.json`, and PNG figures). |

## 3. How to Run Lab L05

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l05_colab.ipynb`](lab_l05_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_05/lab_l05_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch05_a17` CSV/JSON data (CPU-only, no 433.8 MB `.raw16` download needed).

### Option 1 — Instant Offline Run (No Large Download Needed)

The measured [`ae-sweep.csv`](../../data/captures/ch05_a17/ae-sweep.csv) table is already committed in the repository:

```bash
# 1. Run the main Lab L05 evaluation harness
python3 english/companion/chapter_05/run_lab_l05.py --data-dir english/data/captures/ch05_a17

# 2. Include reproducible Worked Example demos (WE 5-1, 5-3, 5-6, 5-8, 5-10)
python3 english/companion/chapter_05/run_lab_l05.py --data-dir english/data/captures/ch05_a17 --demos

# 3. Run standalone ae_control simulation (init_product=4000.0 ms*ISO)
PYTHONPATH=english python3 -m companion.chapter_05.ae_control --output /tmp/ch05-ae
```

### Option 2 — Full Route B (With 433.8 MB `.raw16` Archive from Google Drive)

To inspect the full 28 `.raw16` + `JPEG` frames and regenerate `ae-sweep.csv`, `CH05_REPORT.md`, and figures:

1. Download `ch05_a17_dataset.tar.gz` (`433.8 MB`, `454916207` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1zQsvrGp68z36135-FkKtPbG141BtYQv0/view
   - Chapter folder: https://drive.google.com/drive/folders/1UESlbp69Vu2x3IhFnJrfUAXo8jBtQa4u
2. Verify the SHA-256 checksum, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch05_a17_dataset.tar.gz
# Expected: 1773040ee9a0c4f4c9f91f2c6fb11b3d27107362e81cbeeb38841b4b56340d62
tar -xzf ~/Downloads/ch05_a17_dataset.tar.gz -C english/data/captures/
python3 english/companion/chapter_05/run_lab_l05.py --data-dir english/data/captures/ch05_a17
python3 english/companion/chapter_05/analyze_ch05.py
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Mount a Camera2 RAW-capable Android phone facing a stationary high-contrast scene (dark subject, bright highlight, and mains-powered lamp), connect via `adb`, and run:

```bash
python3 english/companion/chapter_05/capture_ch05.py --serial <DEVICE_SERIAL> --out english/data/captures/ch05_a17
python3 english/companion/chapter_05/analyze_ch05.py
```

## 4. Expected Results & What Each Number Teaches

### Metering Linearity (`20 ms → 40 ms` @ ISO 100) & Equal-Product Allocation (`E = 4000 ms·ISO`)

| Measurement / Setting | Result | What It Teaches |
| --- | --- | --- |
| `dark_raw` / `white_raw` (`20 → 40 ms`) | `2.004×` / `2.008×` | Unclipped linear RAW scales proportionally with exposure. |
| `full_raw` / `full_jpeg` (`20 → 40 ms`) | `1.566×` / `1.167×` | Highlight clipping compresses full-frame RAW; tone mapping compresses JPEG even more. |
| `5B_iso100_040ms` | `40.0 ms`, `fd = 40.2 ms`, `ISO 100`, `raw = 0.3668`, `σ = 31.46 DN` | Lowest noise, but slows frame rate to ~25 fps and risks more motion blur. |
| `5C_alloc_10ms_iso400` | `10.0 ms`, `fd = 33.3 ms`, `ISO 400`, `raw = 0.3649`, `σ = 43.76 DN` | Equal linear brightness, hits the 30 fps floor (`33.3 ms`), higher noise. |
| `5C_alloc_5ms_iso800` | `5.0 ms`, `fd = 33.3 ms`, `ISO 800`, `raw = 0.3646`, `σ = 54.01 DN` | Same `E`, sharpest motion capture, highest white-patch noise `σ`. |

### Delayed Closed-Loop AE (`delay = 2`, Real Measured Radiances, `run_lab_l05.py`)

| Controller Configuration | First Entry | Confirm Frame | Tail-5 `|Err|` | Max `+Overshoot` | Highlight Clip |
| --- | :---: | :---: | ---: | ---: | ---: |
| Smoothed `β = 0.5` (actual base, `init=3200`) | `23` | `25` | `0.21%` | `0.0%` | `0.0%` |
| Direct `β = 1.0` (actual base, `init=3200`) | `11` | `13` | `0.00%` | `0.0%` | `0.0%` |
| Buggy `β = 0.5` (request base, `init=3200`) | `12` | `None` | `20.86%` | `185.9%` | `0.0%` |
| Backlit dark target `0.30` (free, `init=4000`) | `18` | `20` | `0.05%` | `0.0%` | `96.9%` |
| Backlit dark target `0.30` (`highlight_cap=True`) | `None` | `None` | `35.51%` | `0.0%` | `0.0%` |

*(Note: running `ae_control.py` standalone uses `init_product=4000.0` for the darkening step, giving `first=33, confirm=None, tail_err=20.90%, overshoot=198.1%` for `bug_request_base_delay2`.)*

### Optional `--demos` Highlights

- **WE 5-1 (sRGB nonlinearity):** Linear `0.10 → 0.20` (`2.000×`) maps to sRGB `0.3492 → 0.4845` (`1.388×`, not `2.000×`).
- **WE 5-3 (clipping bias):** `[0.2, 0.8]` (`mean = 0.5`) doubled and clipped to `[0.4, 1.0]` gives `mean = 0.7` (`1.4× < 2.0×`).
- **WE 5-6 (allocation infeasibility):** `E = 8, t ≤ 6`: with `g ≤ 4` → `(6.0 ms, g = 1.333, ok)`; with `g ≤ 1.2` → `(6.0 ms, g = 1.2, infeasible_hi, err = −10.0%)`.
- **WE 5-8 (geometric midpoint):** `4 ms → target 16 ms` at `β = 0.5` gives `8.0 ms` in log space (linear mean would be `10.0 ms`).
- **WE 5-10 (confirmation window):** `first = F3`, `confirm = F5`, `max +overshoot = 5.0%`, `tail-3 mean = 0.403333` (`+0.83%`).

## 5. Key Contract Checks & Pitfalls

1. **Always update from `actual` applied exposure, never the latest request:** Using `latest_cmd` under `delay = 2` prevents confirmation (`confirm = None`) and causes `185.9%` overshoot (`198.1%` from `init=4000`).
2. **Separate `SENSOR_EXPOSURE_TIME` from `SENSOR_FRAME_DURATION`:** On the Android 17 phone, exposures `≤ 33 ms` still report `SENSOR_FRAME_DURATION = 33.3 ms` (30 fps floor).
3. **Report infeasibility explicitly rather than hiding it:** In the backlit scene (`5.07×` ratio, target `0.30`), protecting highlights (`highlight_cap=True`) eliminates clipping (`0.0%`) but leaves a `35.51%` residual error on the dark subject.
4. **Always state your tail window and initial product:** WE 5-10 averages the last 3 frames (`+0.83%`), while `simulate_ae_loop` averages the last 5 frames (`tail5_mean_abs_rel_err`).
