# Chapter 12 Companion Code & Lab L12

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_12/lab_l12_colab.ipynb)

**Lab L12: *Trajectories, Remapping, and Field of View/Latency***

## 1. Purpose of Lab L12

Lab L12 teaches how to treat video stabilization as a **geometry + timing + intent** contract—separating motion estimation, path smoothing, inverse remapping, common-crop FoV loss, and camera–IMU synchronization—validated on both a deterministic T13 sequence and four real `30 fps` Android 17 phone (API 37) clips with `396.1 Hz` gyroscope logs.

It verifies four core Chapter 12 concepts (Sections 12.2–12.6, Eqs. 12-1–12-6):

1. **Increment Sign & Inverse Remapping (Sections 12.2 & 12.4, Worked Examples 12-2 & 12-9):** Prove that content shifted by `+3 px` (`x = 10 → 13`) requires forward compensation `c = −3` and inverse lookup `x + 3` in `registration.remap`, whereas flipping the sign doubles drift to `x = 16` (`+6 px`).
2. **Path Smoothing, Pan Intent & False Freezing (Section 12.3, Eqs. 12-2, 12-3 & 12-6, Worked Examples 12-5–12-8):** Compare raw shake (`J = 36.0 px²`), centered 3-pt (`J = 1.3333 px²`, `33.33 ms` lookahead at 30 fps), and causal `a = 0.5` (`J = 4.277344 px²`, `0 ms` lookahead), and verify on real pan take `12B` that a frozen output (`s_k = 0`) hits `J = 0.0` while destroying the pan (`87.60 px` RMSE, `73.63%` FoV).
3. **Rolling Shutter, Hardware OIS+EIS & Clock Sync (Sections 12.5–12.6, Worked Examples 12-12 & 12-13):** Measure real `29.993 fps` timing (`33.3409 ± 0.00001 ms`), `3.845 ms` rolling-shutter skew (`8.03 µs/row` over `479` gaps), hardware OIS+EIS (`12C`) jitter attenuation (`142.7×`, `0.5208 → 0.0037 px²`) vs. **`+23.98 ms`** extra callback delay, and REALTIME clock alignment (`r = 0.9784` at `Δt = 0 ms` vs. `0.72837` at callback arrival `+50.58 ms`).
4. **Common-Crop FoV Cost & Failure Modes (Sections 12.2.4 & 12.4.3, Worked Examples 12-3, 12-10 & 12-11):** Audit exact intersection cropping (`628×472` = `96.49%` single frame; `616×464` = `93.04%` sequence), foreground majority pull in `12D` (both full L1 and 70%-trimmed L1 fail while gyro stays unaffected), and weak-texture rejection (`texture = 0.00965 < 0.01`).

## 2. File Map

| Path | Role |
| --- | --- |
| [`video.py`](video.py) | Core Chapter 12 T13 module: `smooth_path` (causal IIR `k = 0.25` or centered moving average), `common_crop` (largest axis-aligned valid rectangle across masks via monotonic stack), `stabilize` (frame-to-frame-0 `registration.estimate(..., radius=4)` + `registration.remap` with mask propagation), and `experiment` (18-frame 24×32 30 fps baseline writing `sequence.npz` and `video.json`). |
| [`run_lab_l12.py`](run_lab_l12.py) | 8-check offline & real-device Lab L12 verification runner (analytical sign/crop/J checks, real `12A`–`12D` timing/OIS+EIS/pan/sync/FG-pull audits, live `video.stabilize()` on real 12A crops, T13 regression), plus `--demos` for Worked Examples 12-2–12-12. |
| [`lab_l12_colab.ipynb`](lab_l12_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook walking through L12.1–L12.8, sign/smoothing contracts, OIS+EIS latency vs. jitter, `12B` pan intent, IMU clock-sync sweep, `12D` foreground pull, live `video.stabilize()`, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch12.py`](analyze_ch12.py) | Full-archive analyzer generating `ch12_trajectories.csv`, `ch12_smoothing_ablation.csv`, `ch12_clock_offset_sweep.csv`, `ch12_a17_compact.npz`, `ch12_summary.json`, `CH12_REPORT.md`, and Figures 12-8 & 12-9. |
| [`capture_ch12.py`](capture_ch12.py) | Route A live Android Camera2 + `Sensor.TYPE_GYROSCOPE` capture harness (`12A` static OFF, `12B` pan OFF, `12C` OIS+EIS ON, `12D` moving foreground OFF). |
| [`../../data/captures/ch12_a17/`](../../data/captures/ch12_a17/) | Lightweight committed dataset (`ch12_trajectories.csv`, `ch12_smoothing_ablation.csv`, `ch12_clock_offset_sweep.csv`, `ch12_a17_compact.npz`, `ch12_summary.json`, `CH12_REPORT.md`, `manifest_sha256.json`, and `DRIVE_BACKUP.json`). |

## 3. How to Run Lab L12

Run all commands from the repository root (`PYTHONPATH=english` is required for module imports).

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l12_colab.ipynb`](lab_l12_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_12/lab_l12_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the real `ch12_a17` trajectories, IMU sync sweeps, and crop pack (CPU-only, zero extra installs, no archive download required).

### Option 1 — Instant Offline Run (No Large Download Needed)

All CSVs, JSON summaries, and the compact crop pack ([`ch12_a17_compact.npz`](../../data/captures/ch12_a17/ch12_a17_compact.npz)) are already committed:

```bash
# 1. Run the 8-check offline + real Android 17 Lab L12 verification runner
PYTHONPATH=english python3 -m companion.chapter_12.run_lab_l12 --data-dir english/data/captures/ch12_a17

# 2. Include reproducible Worked Example demos (WE 12-2..12-12)
PYTHONPATH=english python3 -m companion.chapter_12.run_lab_l12 --data-dir english/data/captures/ch12_a17 --demos

# 3. Run standalone T13 synthetic translation stabilization baseline
PYTHONPATH=english python3 -m companion.chapter_12.video --output /tmp/ch12-video
```

### Option 2 — Full Route B (With 120.8 MB Archive from Google Drive)

To re-run `analyze_ch12.py` on all four raw `640×480` lossless `I420` + `396.1 Hz` gyroscope clips:

1. Download `ch12_a17_dataset.tar.gz` (`120.8 MB`, `126,647,103` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1W_GNsGdK6sK1e9aN3ZmyrtMuue_BBVFx/view
   - Chapter folder: https://drive.google.com/drive/folders/108xfJjkhSF82JUrI-zpdCAW68ku9iSyB
2. Verify SHA-256, extract, and run:

```bash
shasum -a 256 ~/Downloads/ch12_a17_dataset.tar.gz
# Expected: aafd1362be84b0e648429fc5f9d61d9c5a74cd0d8a55f120ed86934efd7768da
tar -xzf ~/Downloads/ch12_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_12.analyze_ch12 --data-dir english/data/captures/ch12_a17 --fig-dir english/figures-en/ch12
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Connect an Android phone with the shared `BookCamCapture` APK via `adb` and record all four `4 s` takes:

```bash
PYTHONPATH=english python3 -m companion.chapter_12.capture_ch12 --take 12A --install-apk
PYTHONPATH=english python3 -m companion.chapter_12.capture_ch12 --take 12B
PYTHONPATH=english python3 -m companion.chapter_12.capture_ch12 --take 12C
PYTHONPATH=english python3 -m companion.chapter_12.capture_ch12 --take 12D
PYTHONPATH=english python3 -m companion.chapter_12.analyze_ch12 --data-dir english/data/captures/ch12_a17 --fig-dir english/figures-en/ch12
```

## 4. Expected Results & What Each Number Teaches

### 8-Check Lab L12 Runner Summary (`ALL PASS 8/8`)

| Check | Key Verified Metrics | Takeaway |
| --- | --- | --- |
| 1. Analytical sign, smoothing & crop | `sign_peak = 1.00`, `J_raw = 36.0`, `J_cent = 1.3333`, `J_caus = 4.277344`, `FoV = 0.930417` | Exact parity with Worked Examples 12-2, 12-5, 12-6, 12-10, 12-11. |
| 2. Real 30 fps timing & rolling shutter | `29.993 fps`, `Δt = 33.3409 ± 0.00001 ms`, `RS = 3.845 ms` (`8.03 µs/row`) | Real readout is `2.5×` faster than the `20 µs/row` teaching assumption. |
| 3. Hardware OIS+EIS (`12C`) vs. OFF (`12A`) | `J_2d: 0.5208 → 0.0037 px²` (`142.7×`), gain `-66.9%`, latency **`+23.98 ms`** | Hardware stabilization wins smoothness while paying measurable pipeline delay (`56.37 → 80.35 ms`). |
| 4. Handheld pan intent (`12B`) | `L = 2`: `FoV = 98.86%`, `err = 6.88 px` · `a = 0.10`: `lag = 32.3 px`, `FoV = 90.66%` · freeze: `FoV = 73.63%`, `err = 87.6 px` | Smoothness alone (`J = 0.0`) hides catastrophic pan failure. |
| 5. Camera–IMU clock alignment | `12A`: `r(0 ms) = 0.9784` vs. callback `+50.58 ms` `r = 0.72837` · `12B`: `r(0 ms) = 0.9951` | Always align on `SENSOR_TIMESTAMP`, never callback arrival time. |
| 6. Foreground pull (`12D`) | `full_L1 r = -0.392` (`-493 px`), `trim70 r = -0.411` (`-486 px`), gyro `J = 0.264` | Even 70%-trimmed robust estimation breaks when a moving foreground exceeds half the frame. |
| 7. Live `video.stabilize()` on real `12A` crops | `J_raw = 0.875 → causal = 0.028 / L2 = 0.027`, crop `(1, 1, 39, 39)` (`90.25%`), blank rejected (`tex = 0.00965`) | Real crop matches T13 contract; weak texture triggers explicit failure. |
| 8. T13 synthetic regression (`video.py`) | `causal_rms = 0.424`, `L2_rms = 0.549` (raw `2.937`), `lookahead = 66.67 ms`, `crop = 0.8021` | Zero-lookahead causal smoothing pays lag rather than buffer delay. |

### Optional `--demos` Highlights

- **Demo A (WE 12-2/12-9):** Peak at `x = 13` (shift `+3`) restores to `x = 10` with inverse `+3`, or drifts to `x = 16` (`+6`) with wrong sign `-3`.
- **Demo B (WE 12-4):** Single misestimated increment turns `[0, 2, 1, 3]` into `[0, 2, 2, 4]` (permanent `+1 px` bias).
- **Demo C (WE 12-5/12-6/12-7):** Centered `s = [0, 1, 2, 1, 0]`, `c = [0, -2, 2, -2, 0]` (`J = 1.3333`, `33.33 ms`) vs. causal `a = 0.5` `s = [0, 1.5, 0.75, 1.875, 0.9375]`, `c = [0, -1.5, 0.75, -1.125, 0.9375]` (`J = 4.277344`, `0 ms`).
- **Demo D (WE 12-8):** Ideal pan `q_k = k` and frozen `s = 0` both score `J = 0.0 px²`, while frozen lag hits `-5.0 px` at frame 5.
- **Demo E (WE 12-10/12-11/12-12):** Single `(+12, +8)` → `628×472` (`0.964896`); sequence intersection → `616×464` (`0.930417`); `480` rows at `20 µs/row` → `479` gaps = `9.58 ms` (`0.00958 rad` at `1 rad/s`).

## 5. Key Contract Checks & Pitfalls

1. **Keep increment and inverse-lookup signs straight:** `registration.remap(img, dx, dy)` takes the **inverse lookup offset**, so a content shift `+3` requires `+3` (corresponding to forward compensation `-3`).
2. **Do not compare methods on per-method favorable crops:** Always intersect validity masks across all compared methods to evaluate on one common rectangle.
3. **Never confuse `video.py` (T13) defaults with L12 hand rules:** T13 matches every frame to frame `0`, uses causal `k = 0.25`, and shortens centered windows symmetrically at endpoints; the L12 hand rule chains neighboring frames and keeps centered-window endpoints fixed.
4. **Never drop weak-texture or foreground-pull frames silently:** Keep failures visible in logs and reports, and never substitute ground truth transforms at runtime.
