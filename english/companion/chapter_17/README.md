# Chapter 17 Companion Code & Lab L17

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_17/lab_l17_colab.ipynb)

**Lab L17: *Quantization Fidelity, Operator Surgery, and Live QNN Deployment***

## 1. Purpose of Lab L17

Lab L17 teaches how to verify edge-AI deployment claims with **numerical fidelity**, **actual execution-provider attribution**, and **end-to-end latency budgets**—combining self-contained host quantization checks (Track T0) with real on-device Qualcomm QNN measurements from a Snapdragon phone (Android `16`, API `36`, `Adreno 622`).

It verifies four core Chapter 17 concepts on real data (Sections 17.1–17.6 & 17.8):

1. **Integer Quantization & Calibration Mismatch (Section 17.3, Worked Examples 17-5–17-7):** Run uint8 activations (`z = 0`), per-channel symmetric int8 weights, and int32 dot-product accumulation on a `10 → 16 → 4` residual SR MLP (Track T0) and compare against QDQ `W8A8` / `W8A16` ONNX models (Track T1). Normal calibration keeps error small (`0` clipped in T0; `56.75 dB` vs. FP32 in T1), while dark calibration destroys bright patches (`0.3×` T0 clips `972/1296` samples; `0.25×` T1 drops PSNR from `56.75 dB` → **`6.95 dB`**).
2. **Requested vs. Actual Backend Attribution (Section 17.4.2, Worked Example 17-13):** Record explicit backend failures instead of substituting CPU timings: `QNN_HTP_V81` logs **`UNAVAILABLE_PERMISSION_BOUNDARY`** (Android 16 SELinux `Enforcing` restricts `/dev/fastrpc-cdsp` to `system:system`), and `NNAPI_FP32` logs **`NNAPI_INIT_FAILED`** because the ORT binary omits NNAPI.
3. **Operator-Fallback Surgery (Section 17.2.3, Worked Example 17-13):** Inspect profiler node-provider counts to expose why `quicksr_fallback.onnx` (`bicubic Resize + InstanceNorm2d`) splits into hybrid `1 QNN + 1 CPU` at **`317.52 ms`**—slower than 1-thread CPU (`253.49 ms`). Rewriting to `bilinear Resize + DepthToSpace` reaches `100% QNN` at **`81.45 ms`** (**`3.90×` speedup**).
4. **End-to-End Amdahl Ceiling & Sustained Thermal Load (Sections 17.5–17.6, Eq. 17-2, Worked Example 17-12):** Adding reference Camera2 YUV acquisition (`60.48 ms`) plus measured preprocess (`2.56 ms`) and postprocess (`7.46 ms`) fixes **`T_fixed = 70.50 ms`**. Offloading QuickSRNet-2× inference to `QNN Adreno 622 GPU` (`253.49 → 77.36 ms`, `3.28×` kernel speedup) yields **`2.19×`** end-to-end (`323.99 → 147.86 ms`), bounded by the **`4.60×`** Amdahl ceiling. Over 45 s sustained load, `QNN GPU` delivers `574` frames (`12.76 fps`) vs. `237` frames (`5.27 fps`, **`2.42×`**) on CPU 4T.

## 2. File Map

| Path | Role |
| --- | --- |
| [`run_lab_l17.py`](run_lab_l17.py) | Main offline Lab L17 verification harness: T0 `10→16→4` integer-emulated quantization & dark-calibration clipping check, T1 `ch17_summary.json` contract assertions (fallback speedup, sustained ratio, HTP boundary, Amdahl ceiling), and `--demos` for Worked Examples 17-2, 17-3, 17-5–17-7, 17-11, and 17-12. |
| [`lab_l17_colab.ipynb`](lab_l17_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook running strictly offline on NumPy + `ch17_snapdragon` CSV/JSON (no `torch`/`onnx`/`onnxruntime` required), covering T0 quantization & dark-cal clipping, optional C++17 parity, backend/quantization matrices, fallback surgery, Amdahl ceiling, 45 s thermal load, and Guiding Questions (`Q1`–`Q4`). |
| [`deployment.py`](deployment.py) | T0 CPU quantized matrix execution (`quantize_model`, `infer_quantized`, `timing`): uint8 inputs (`z=0`), per-channel symmetric int8 weights, int32 accumulation, float `tanh`/bias/residual. Accepts optional `--model`; trains the deterministic `seed=1505` T15 checkpoint via `chapter_14.learning` if `english/models/t15/checkpoint.json` is absent. |
| [`native_conversion.py`](native_conversion.py) | Generates checked C++17 `model.h` constants from a `book-tanh-sr-quant-v1` JSON, compiles `native_backend.cpp` (`g++ -std=c++17 -O2`), validates `< 1e-10` parity and clip counts vs. NumPy, and logs SHA-256 hashes and 1000-call timings. Accepts optional `--model`; invokes `deployment.experiment` if no prebuilt JSON exists. |
| [`native_backend.cpp`](native_backend.cpp) | Standalone C++17 CPU implementation using `std::nearbyint` (ties-to-even), `int32_t` accumulation, `std::tanh`, and `steady_clock` timing (10 warmups, 1000 repeats, upper index `900`). |
| [`analyze_ch17.py`](analyze_ch17.py) | Offline analyzer turning `ch17_bench.json` (and optional pulled `device_outputs/` + model refs) into the 5 CSVs, `ch17_summary.json`, `CH17_REPORT.md`, and figures (pass `--out` to avoid overwriting committed files). |
| [`export_imaging_models.py`](export_imaging_models.py) | *Optional (PyTorch/ONNX)*: trains `QuickSRNet2x` (`41,356` params) and `LowLightUNet` (`53,307` params) on `snapdragon_chart_ref.png`, exports 8 static-shape opset-17 ONNX models (`FP32`, `W8A8`, `0.25×` dark-cal `W8A8`, `W8A16`, fallback graph), and writes `model_manifest.json` + binary inputs/refs. |
| [`android_qnn_bench/`](android_qnn_bench/) | *Optional Route A (Android SDK/AAR)*: `build_qnn_apk.sh`, `AndroidManifest.xml`, `QnnBenchActivity.java`, and `QnnFileProvider.java` building the signed APK bundling ONNX Runtime Android QNN `1.29.0` + `com.qualcomm.qti:qnn-runtime:2.42.0`. |
| [`run_qnn_snapdragon.py`](run_qnn_snapdragon.py) | *Optional Route A (device)*: pushes ONNX models + inputs over `adb`, launches `QnnBenchActivity`, polls `ch17_bench.json`, and pulls output `.bin` tensors from an attached Snapdragon phone. |
| [`../../data/captures/ch17_snapdragon/`](../../data/captures/ch17_snapdragon/) | Committed lightweight dataset (`ch17_bench.json`, `ch17_summary.json`, `CH17_REPORT.md`, `device_info.json`, `DRIVE_BACKUP.json`, 5 CSV tables, and `snapdragon_chart_ref.png`). |

## 3. How to Run Lab L17

Run all commands from the repository root (Python 3.9+; `native_conversion.py` also requires `g++` with C++17 support).

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l17_colab.ipynb`](lab_l17_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_17/lab_l17_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–6 strictly offline on NumPy + `ch17_snapdragon` CSV/JSON (zero `torch`, `onnx`, `onnxruntime`, GPU, or `28.0 MB` download required).

### Option 1 — Instant Offline Run (No Phone, No QNN SDK, No Download Needed)

```bash
# 1. Run the main Lab L17 harness (writes t0_quant/t0_quant_check.json)
PYTHONPATH=english python3 -m companion.chapter_17.run_lab_l17 \
    --data english/data/captures/ch17_snapdragon --output /tmp/ch17-l17

# 2. Include reproducible Worked Example demos (WE 17-2, 17-3, 17-5..17-7, 17-11, 17-12)
PYTHONPATH=english python3 -m companion.chapter_17.run_lab_l17 \
    --data english/data/captures/ch17_snapdragon --output /tmp/ch17-l17 --demos

# 3. Run T0 quantized CPU deployment & C++17 native parity validation
PYTHONPATH=english python3 -m companion.chapter_17.deployment --output /tmp/t17-deployment
PYTHONPATH=english python3 -m companion.chapter_17.native_conversion --output /tmp/t17-native

# 4. Re-run analyze_ch17.py offline against committed telemetry (skips tensor crops if models absent)
PYTHONPATH=english python3 -m companion.chapter_17.analyze_ch17 \
    --data english/data/captures/ch17_snapdragon \
    --models /tmp/ch17_models \
    --figures /tmp/ch17-figs \
    --out /tmp/ch17-analyze
```

### Option 2 — Full Route B (With 28.0 MB Archive from Google Drive)

To verify exact bit-level numerical fidelity on all pulled `.bin` output tensors and regenerate Figure 17-5 (`ch17_quant_fidelity_snapdragon.png`):

1. Download `ch17_snapdragon_dataset.tar.gz` (`28.0 MB`, `29,321,061` bytes) from Google Drive:
   - Archive: https://drive.google.com/file/d/1adVqdPocUTZ8lAsgatDnoqGlgxRz13Fu/view
   - Chapter folder: https://drive.google.com/drive/folders/1sUz571wc0aiI8ZkW03UxcY_hYPzKpcaN
2. Verify the SHA-256 checksum and extract:

```bash
shasum -a 256 ~/Downloads/ch17_snapdragon_dataset.tar.gz
# Expected: 79b53af75ac79d33014bb131df15446fd21d5eac8fdef2425201ed88d045dafa
tar -xzf ~/Downloads/ch17_snapdragon_dataset.tar.gz -C english/data/captures/ch17_snapdragon/
```

### Option 3 — Route A (Optional Live Deployment on Your Own Snapdragon Phone)

Requires PyTorch, ONNX, ONNX Runtime, Android SDK (`build-tools/36.1.0`, `platforms/android-36.1`), pre-fetched `ort-qnn.aar` / `qnn-runtime.aar` in `/tmp/ort-qnn/`, and a Snapdragon Android device connected over `adb`:

```bash
PYTHONPATH=english python3 -m companion.chapter_17.export_imaging_models \
    --image english/data/captures/ch17_snapdragon/snapdragon_chart_ref.png --out /tmp/ch17_models
bash english/companion/chapter_17/android_qnn_bench/build_qnn_apk.sh
PYTHONPATH=english python3 -m companion.chapter_17.run_qnn_snapdragon \
    --install-apk --sustained-sec 45 --out english/data/captures/ch17_snapdragon
PYTHONPATH=english python3 -m companion.chapter_17.analyze_ch17 \
    --data english/data/captures/ch17_snapdragon --models /tmp/ch17_models --figures english/figures-en/ch17
```

## 4. Expected Results & What Each Number Teaches

### Track T0 — Host Quantization & Native C++17 Parity (Verified Offline)

- **`run_lab_l17.py` (fixed-seed `17` MLP, test scene `300`, `1,296` patch samples):**
  - Normal calibration: `max_abs_vs_float = 0.00571`, `clipped = 0`.
  - Dark calibration (`0.3×`): `max_abs_vs_float = 0.16118`, `clipped = 972`.
- **`deployment.py` (deterministic T15 `book-tanh-sr-v1`, scenes `300–304`):**
  - Calibrated: `max_abs_vs_float = 0.00335–0.00477`, `clipped = 0` on all 5 scenes.
  - Dark calibration (`0.3×`): `max_abs_vs_float = 0.12813–0.17936`, `clipped = 954–1,134` per `1,296` samples.
  - Warm host timings (`10` warmups, `100` calls): NumPy float median `0.014 ms` vs. NumPy quantized emulation median `0.047 ms` (host Python/NumPy emulation is **slower** than float and does not prove phone acceleration).
  - Integer accumulator bounds: first dot `9×255×127 = 291,465`, hidden head `16×127² = 258,064` (both far below `int32` max).
- **`native_conversion.py` (Apple clang `17.0.0`, `-std=c++17 -O2`, `1,000` calls after `10` warmups):**
  - Max discrepancy vs. quantized NumPy: **`5.55×10⁻¹⁷ – 1.11×10⁻¹⁶`** (`< 10⁻¹⁰` contract), `clipped = 0` matching NumPy.
  - Native median inference: `0.0120–0.0126 ms` (kernel only; I/O and startup excluded).

### Track T1 — Snapdragon Phone (`ORT 1.29.0` + `QNN 2.42.0`)

| Case (QuickSRNet-2×, `256²→512²`) | Actual Backend | Median (ms) | P90 (ms) | FPS | PSNR vs. FP32 (dB) | PSNR vs. GT (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sr_cpu_1t_fp32` | `CPU_1T_FP32 (10 CPU nodes)` | `253.49` | `269.82` | `3.94` | `120.0` | `39.72` |
| `sr_cpu_4t_fp32` | `CPU_4T_FP32 (10 CPU nodes)` | `217.54` | `231.55` | `4.60` | `120.0` | `39.72` |
| `sr_cpu_4t_w8a8` | `CPU_4T_W8A8 (15 CPU nodes)` | `71.86` | `72.64` | `13.92` | `56.75` | `39.56` |
| `sr_cpu_4t_w8a8_darkcal` | `CPU_4T_W8A8_DARKCAL (15 CPU nodes)` | `70.67` | `71.42` | `14.15` | **`6.95`** | **`6.93`** |
| `sr_cpu_4t_w8a16` | `CPU_4T_W8A16 (42 CPU nodes)` | `218.74` | `224.09` | `4.57` | `87.36` | `39.72` |
| `sr_qnn_gpu_adreno622` | `QNN_GPU_ADRENO622 (100% QNN)` | **`77.36`** | `80.78` | `12.93` | **`120.0`** | `39.72` |
| `sr_nnapi_fp32` | `NNAPI_INIT_FAILED` | — | — | — | — | — |
| `sr_qnn_htp_v81` | `UNAVAILABLE_PERMISSION_BOUNDARY` | — | — | — | — | — |

- **LowLightUNet (`256²→256²`, `53,307` params):** `W8A16` achieves `68.01 dB` vs. FP32 (shadow `Y < 0.25` MAE `0.000213`, **`7.0×` lower** than `W8A8`'s `0.001487` at `54.79 dB`), while `QNN GPU` runs in `88.01 ms` (`120.0 dB` cap).
- **Operator-Fallback Surgery (17C):** `quicksr_fallback.onnx` (`1 QNN + 1 CPU` hybrid) = **`317.52 ms`** vs. rewritten `quicksr_fp32.onnx` (`100% QNN`) = **`81.45 ms`** (**`3.90×` speedup**).
- **End-to-End Budget (17D, `T_fixed = 60.48 + 2.56 + 7.46 = 70.50 ms`):** `CPU 1T` `323.99 ms` → `QNN GPU` `147.86 ms` (**`2.19×`**); ideal `0 ms` inference = `70.50 ms` (**`4.60×`** Amdahl ceiling).
- **Sustained 45 s Load (17E):** `CPU 4T` `237` frames (`5.27 fps`, peak `cpu-max-virtual = 45.3 °C`) vs. `QNN GPU` `574` frames (`12.76 fps`, **`2.42×`**, peak `cpu-max-virtual = 44.6 °C`, peak `gpu-max-virtual = 38.4 °C`).

### Optional `--demos` Highlights

- **Demo A (WE 17-2 / 17-3):** Transposing `[[0.1, 0.2], [0.3, 0.4]]` keeps shape and mean identical while changing grid cells (`max|Δ| = 0.1`); `pred_fp32 = pred_q = 0.4` vs. target `0.7` yields `model_diff = 0.0`, `task_error = -0.3`, `task_mse = 0.09`.
- **Demo B (WE 17-5 / 17-6):** `s = 0.02, z = 128`: `x = 0.134 → q = 135, x_hat = 0.14, err = 0.006 ≤ 0.01`; halfway `x = 0.13` rounds to `6` (ties-to-even) vs. `7` (away-from-zero); `x = 3.0 → q_raw = 278 → q = 255, x_hat = 2.54, err = 0.46 > 0.01`.
- **Demo C (WE 17-7):** `100 × (-10) = -1000`, dequantized `-0.02`, bounds `291,465` and `258,064` (`fits_int32 = True`).
- **Demo D (WE 17-11):** On `1..100`, nearest-rank P90 is index `89` (`90.0`) vs. NumPy linear interpolation (`90.1`).
- **Demo E (WE 17-12 & Eq. 17-2):** Teaching budget `100 ms → 70 ms` (`1.4286×`), ceiling `60 ms` (`1.6667×`); Snapdragon `QNN GPU` `147.86 ms` (`2.19×`), ceiling `4.60×`.

## 5. Key Contract Checks & Pitfalls

1. **Always check calibration factor & speedup consistency:** In the committed snapshot, [`CH17_REPORT.md`](../../data/captures/ch17_snapdragon/CH17_REPORT.md) shows legacy text (`0.3×` dark-cal and `3.42×`/`2.42×` vs. CPU 1T/4T). The actual T1 ONNX script (`export_imaging_models.py`) uses **`0.25×`** dark calibration (while T0 `deployment.py` uses `0.3×`), and `analyze_ch17.py` computes **`3.28×`** (`253.49 / 77.36`) vs. CPU 1T and **`2.81×`** (`217.54 / 77.36`) vs. CPU 4T (`2.42×` is the 45 s sustained throughput ratio `574 / 237`).
2. **Do not confuse `PSNR vs. FP32` with `PSNR vs. GT`:** The 140-step chart-trained `QuickSRNet-2×` reaches `39.72 dB` vs. GT (below bicubic `45.38 dB` in `model_manifest.json`) because it serves as a deployment/quantization benchmark, not a SOTA SR model.
3. **Never compare different thermal zones as the same temperature:** `cpu-max-virtual` (`45.3 °C`) and `gpu-max-virtual` (`38.4 °C`) measure distinct on-chip sensors; sustained GPU offload's verified advantage is throughput (`2.42×`) with slightly lower peak `cpu-max-virtual` (`44.6 °C`).
4. **Always inspect node-provider counts and report failures verbatim:** A hybrid `QNN + CPU` graph can be slower than pure CPU; unverified backends (`QNN_HTP_V81`, `NNAPI_FP32`) must remain marked unavailable rather than backfilled with CPU numbers.
