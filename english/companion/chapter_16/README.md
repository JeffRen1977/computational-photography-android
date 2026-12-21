# Chapter 16 Companion Code & Lab L16

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_16/lab_l16_colab.ipynb)

**Lab L16: *Live Android Camera2 Telemetry and Bounded Replay***

## 1. Purpose of Lab L16

Lab L16 pairs the **offline bounded frame-contract replay** (Track T0, reusing `chapter_15/replay.py`) with **real Android Camera2 hardware telemetry** (Track T1, captured on an Android 17 phone, API 37, Camera `0`, `FULL`, `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME`).

It verifies four core Chapter 16 hardware contracts (Sections 16.2–16.6):

1. **Multi-Stream Session Matrix (`16A`, Section 16.2.2):** Test `10` concurrent stream configurations (`S1`–`S10`, `1` to `5` streams including `3×YUV + RAW + JPEG`) to confirm `onConfigured` success and teardown latency (`10/10` configured, median close `97.72 ms`).
2. **Asynchronous Multi-Stream Arrival & Copy Cost (`16B`, Sections 16.3.3 & 16.4.1):** Measure arrival relative to `SENSOR_TIMESTAMP` (start of exposure on the shared `REALTIME` clock). On all `15` frames, `RAW` arrives *before* `PARTIAL_1` and `TotalCaptureResult`, while `YUV` and `JPEG` arrive *after* `TotalCaptureResult`; single-thread `RAW` CPU copy P90 (`39.11 ms`) exceeds the `33.33 ms` (`30 fps`) frame period.
3. **Stride Padding, `HardwareBuffer` Handle Handoff & `maxImages` Exhaustion (`16C`, Sections 16.4.2–16.4.3, Worked Example 16-8):** Show `4080×3064 YUV_420_888` returns `rowStride = 4096` (`16 B/row` padding), `HardwareBuffer` handle acquisition (`0.0317 ms`) vs. stride-packed CPU copy (`22.325 ms`, `703.7×` ratio), and `maxImages = 3` raising `IllegalStateException` with all `3` held images released in `finally`.
4. **Atomic `captureBurst()` & Hardware ISP Latency (`16D`, Sections 16.5.1–16.5.2, Worked Example 16-13):** Audit a 3-frame HDR bracket (line-time quantized `[2.494, 9.998, 39.992] ms`, start-to-start span `69.50 ms`, motion window `109.49 ms`), an 8-frame `15 ms` RAW MFNR burst locked at `33.33 ms` (`30.00 fps`, zero drops), and `NR × Edge` ISP latency (`OFF` `52.97 ms` vs. `FAST` `82.93 ms` YUV).

## 2. File Map

| Path | Role |
| --- | --- |
| [`__init__.py`](__init__.py) | Re-exports `Buffer`, `Ledger`, and `run_replay` from `companion.chapter_15.replay`. |
| [`run_lab_l16.py`](run_lab_l16.py) | End-to-end Lab L16 runner: runs T0 bounded replay (`close_count == 1`), re-derives T1 CSVs/JSON/report/figures via `analyze_ch16.py` into `--output`, asserts all `16A–16D` hardware contracts, and supports `--demos` (WE 16-2/7, 16-8, 16-9/10, 16-13). |
| [`lab_l16_colab.ipynb`](lab_l16_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook covering T0 bounded replay, `16A` stream matrix, `16B` async arrival order & copy cost, `16C` YUV stride & `HardwareBuffer` zero-copy, `16D` `captureBurst()` & ISP latency, and Guiding Questions (`Q1`–`Q4`). |
| [`analyze_ch16.py`](analyze_ch16.py) | Parses `ch16_bench.json`, emits `stream-matrix.csv`, `async-timeline.csv`, `yuv-copy-bench.csv`, `burst-bench.csv`, `ch16_summary.json`, `CH16_REPORT.md`, and Figures 16-6 & 16-7. |
| [`capture_ch16.py`](capture_ch16.py) | Route A live Android Camera2 capture script invoking `Ch16BenchRunner` in the shared `BookCamCapture` APK (`english/companion/common/android_app/`). |
| [`../../data/captures/ch16_a17/`](../../data/captures/ch16_a17/) | Committed Android 17 telemetry dataset (`ch16_bench.json`, `ch16_summary.json`, `stream-matrix.csv`, `async-timeline.csv`, `yuv-copy-bench.csv`, `burst-bench.csv`, `capabilities.json`, `hw_profile.json`, `CH16_REPORT.md`, `DRIVE_BACKUP.json`, `dumpsys_media_camera.txt`, and reference frames). |

## 3. How to Run Lab L16

Run all commands from the repository root.

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l16_colab.ipynb`](lab_l16_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_16/lab_l16_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 on the committed `ch16_a17` telemetry CSVs and JSON summaries (CPU-only, no phone or `1.7 MB` download required).

### Option 1 — Instant Offline Run (Uses Committed `ch16_a17` Telemetry)

```bash
# 1. Run T0 bounded replay + T1 Android 17 telemetry verification & figure regeneration
PYTHONPATH=english python3 -m companion.chapter_16.run_lab_l16 \
  --data english/data/captures/ch16_a17 --output /tmp/ch16-l16

# 2. Include reproducible Worked Example demos (WE 16-2/7, 16-8, 16-9/10, 16-13)
PYTHONPATH=english python3 -m companion.chapter_16.run_lab_l16 \
  --data english/data/captures/ch16_a17 --output /tmp/ch16-l16 --demos

# 3. Run standalone telemetry analyzer into a temporary directory
PYTHONPATH=english python3 -m companion.chapter_16.analyze_ch16 \
  --data english/data/captures/ch16_a17 --figures /tmp/ch16-figs --out /tmp/ch16-derived
```

### Option 2 — Full Route B (With `1.7 MB` Archive from Google Drive)

If you do not have the dataset locally, download `ch16_a17_dataset.tar.gz` (`1.7 MB`, `1,804,325` bytes) from Google Drive:

- Archive: https://drive.google.com/file/d/1c5SerGdveJGgkV34Snpf3RHJ_38lH3_w/view
- Chapter folder: https://drive.google.com/drive/folders/1MJvAMTRP0GW2FLhNCkP-CoUdqmlmYprc

```bash
shasum -a 256 ~/Downloads/ch16_a17_dataset.tar.gz
# Expected: 6b0f2d6955f2e5a140c8c0e9c07471c2f9bac7c68c8e302dfde5d65c106d0584
tar -xzf ~/Downloads/ch16_a17_dataset.tar.gz -C english/data/captures/
PYTHONPATH=english python3 -m companion.chapter_16.run_lab_l16 \
  --data english/data/captures/ch16_a17 --output /tmp/ch16-l16
```

### Option 3 — Route A (Live Capture on Your Own Android Device)

Build and sign the public-API `BookCamCapture` APK, connect a Camera2 `FULL` or `LEVEL_3` Android phone via `adb`, and run:

```bash
bash english/companion/common/build_apk.sh
PYTHONPATH=english python3 -m companion.chapter_16.capture_ch16 --install-apk --out english/data/captures/ch16_a17
PYTHONPATH=english python3 -m companion.chapter_16.run_lab_l16 \
  --data english/data/captures/ch16_a17 --output /tmp/ch16-l16
```

## 4. Expected Results & What Each Number Teaches

### Measured Android 17 Telemetry Summary (`ch16_a17`)

| Experiment | Metric | Verified Value | Takeaway |
| --- | --- | --- | --- |
| `16A` Stream matrix | Configured / median open, config, close | `10/10` · `21.22 / 51.36 / 97.72 ms` | Proves session configuration up to `5` streams (`S10`); frame delivery is tested in `16B–16D`. |
| `16B` Async order | Medians vs. SOE (`15` frames) | `STARTED +11.46`, `RAW +28.11`, `PARTIAL_1 +62.0`, `TOTAL +71.2`, `YUV +80.61`, `JPEG +136.51 ms` | `RAW` precedes metadata while `YUV`/`JPEG` follow it—pair strictly by `SENSOR_TIMESTAMP`. |
| `16B` Callback copy | `RAW` median / P90 (`25.1 MB`) | `33.11 / 39.11 ms` (`YUV 4.57`, `JPEG 1.99 ms`) | Single-thread `RAW` copy P90 exceeds `33.33 ms` (`30 fps` period). |
| `16C` YUV `4080×3064` | `rowStride` / padding / `U pixelStride` | `4096` / `16 B` / `2` | Never assume tightly packed NV12/I420; always read per-plane strides. |
| `16C` Zero-copy | `HardwareBuffer` vs. bulk vs. packed copy | `0.0317` vs. `10.056` vs. `22.325 ms` (`703.7×`) | Handle handoff avoids CPU copy; real end-to-end gain needs a GPU/NPU consumer. |
| `16C` Exhaustion | `maxImages = 3` held | `IllegalStateException`, `released_in_finally = 3` | Always wrap `Image` ownership in `try { ... } finally { image.close(); }`. |
| `16D` HDR 3-frame | Actual exposures / span / motion window | `[2.494, 9.998, 39.992] ms` / `69.50` / `109.49 ms` | Exposures quantize to whole sensor line times; frame duration floors at `33.336 ms`. |
| `16D` MFNR 8-frame | `Δt` / total span / SOE-to-RAW | `33.33 ms` (`30.00 fps`) / `233.31` / `31.77 ms` | Atomic `captureBurst()` holds steady `30 fps` cadence with zero drops. |
| `16D` ISP `NR×Edge` | YUV / JPEG median latency | `OFF 52.97/88.71`, `FAST 82.93/139.14`, `HQ 82.91/140.63 ms` | Enabling `FAST`/`HQ` adds `~30 ms` YUV and `~51 ms` JPEG latency. |

### Optional `--demos` Output (`run_lab_l16.py --demos`)

- **Demo A (WE 16-2/7):** Pair order `[102, 101]`, `dt = 33,333,333 ns` (`30.00 fps`).
- **Demo B (WE 16-8):** Strided `2×2` samples `[32, 64, 96, 128]`; `origin = 1` gives `last_offset = 7` (rejected for `limit = 7`).
- **Demo C (WE 16-9/10):** `maxImages − held = 1` (`latest safe = False`); `30 fps` vs. `45 ms` → `22.222 fps` capacity, `7.778 fps` deficit, `23.333` frames smooth-flow backlog after `3 s`.
- **Demo D (WE 16-13):** Verifies `HDR_3frame_YUV` in `burst-bench.csv`: actual `[2.494, 9.998, 39.992] ms`, span `69.50 ms`, motion `109.49 ms`, `soe_to_yuv = [59.97, 48.5, 87.96] ms`.

## 5. Key Contract Checks & Pitfalls

1. **Key naming difference (`sof_to_*` vs. `soe_to_*`):** Raw `ch16_bench.json` keys use `sof_to_*_ms`, while derived CSVs and `ch16_summary.json` use `soe_to_*_ms`; both measure arrival minus `SENSOR_TIMESTAMP` (start of exposure on the `REALTIME` clock).
2. **Never subtract across `UNKNOWN` timestamp sources:** Computing `soe_to_yuv_ms` against `SystemClock.elapsedRealtimeNanos()` is valid *only* when `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME`.
3. **Configuration ≠ streaming:** Passing `16A` (`onConfigured`) verifies the HAL accepted the stream tuple, not sustained `30 fps` frame delivery under CPU/ISP load.
4. **Every `Image` must close once:** Always release buffers in `finally`—even on exceptions, timeouts, and camera disconnects—and guard open callbacks with a session generation counter (`singleTop` + `AtomicBoolean`).
