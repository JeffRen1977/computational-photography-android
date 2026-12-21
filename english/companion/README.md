# Companion Code Package (`english/companion/`)

This directory contains all companion source code for *Computational Photography on Android Systems: Principles, Algorithms, and Mobile Imaging Practice* — theory/algorithm modules, real-device Android Camera2 capture & analysis scripts, lab harnesses, and integrated project runners — organized into per-chapter folders.

Run any chapter module from the repository root:

```sh
PYTHONPATH=english python3 -m companion.chapter_02.raw_data --help
```

Or run standalone chapter capture/lab scripts directly:

```sh
python3 english/companion/chapter_01/capture_ch01.py --serial <DEVICE_SERIAL>
python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_a17
```

## Interactive Google Colab Notebooks (Labs L01–L17)

Every lab runs step by step in your browser on **CPU-only** (free Colab tier or Gemini AI Pro) with **zero extra installs** and **no large Drive downloads**—all metadata, CSVs, JSON summaries, and compact real-device `.npz` arrays are already in this repository:

| Lab | Chapter Topic | One-Click Colab |
|---|---|---|
| **L01** | Introduction & Real RAW Comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_01/lab_l01_colab.ipynb) |
| **L02** | Optics, Sensors & Photon Transfer Curve | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_02/lab_l02_colab.ipynb) |
| **L03** | Minimal ISP & Stage-by-Stage Diagnosis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_03/lab_l03_colab.ipynb) |
| **L04** | Autofocus (CDAF/PDAF) & VCM Timing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_04/lab_l04_colab.ipynb) |
| **L05** | Auto Exposure & Constrained Control | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_05/lab_l05_colab.ipynb) |
| **L06** | White Balance & Color Science | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_06/lab_l06_colab.ipynb) |
| **L07** | Image Quality Evaluation & Tuning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_07/lab_l07_colab.ipynb) |
| **L08** | HDR Imaging & Tone Mapping | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_08/lab_l08_colab.ipynb) |
| **L09** | Low-Light & Multi-Frame Denoising | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_09/lab_l09_colab.ipynb) |
| **L10** | Multi-Camera Calibration, Depth & Fusion | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_10/lab_l10_colab.ipynb) |
| **L11** | Portraits, Depth of Field & Bokeh | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_11/lab_l11_colab.ipynb) |
| **L12** | Video Stabilization & Temporal Consistency | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_12/lab_l12_colab.ipynb) |
| **L13** | Image & Video Super-Resolution | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_13/lab_l13_colab.ipynb) |
| **L14** | Learning-Based ISP & Neural Imaging | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_14/lab_l14_colab.ipynb) |
| **L15** | Buffers & Discrete-Event Pipeline Replay *(offline sim)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_15/lab_l15_colab.ipynb) |
| **L16** | Android Camera2 Telemetry & Bounded Replay | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_16/lab_l16_colab.ipynb) |
| **L17** | Edge AI Quantization & QNN Profiling *(offline path)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_17/lab_l17_colab.ipynb) |

## Directory Layout

- `common/` — Shared Android Camera2 capture APK (`android_app/`), build script (`build_apk.sh`), and `adb` host utilities (`capture_common.py`) reused across all device-capture chapters.
- `chapter_01/` .. `chapter_18/` — Per-chapter companion code, real-device capture scripts, and lab runners.
- `projects/` — End-to-end Appendix A project runners (`project_core.py`, `project_systems.py`).

## Classification by Chapter

| Chapter | Folder & Companion File(s) | Core Functions & Purpose |
|---|---|---|
| **Ch 01** — Introduction & Experimental Methods | `chapter_01/capture_ch01.py`, `chapter_01/analyze_ch01.py`, `chapter_01/run_lab_l01.py` | Real Android 17 Camera2 capture & analysis, and the Lab L01 runner (reads `.raw16` when extracted, otherwise the bundled real scanline `ch01_l01_scanline.npz`; prints Table 1-7 plus the Exp 1B/1C audits and plots A/B/C/X with Ω_f/Ω_e) |
| **Ch 02** — Optics, Image Sensors, and RAW | `chapter_02/sensor.py`, `chapter_02/raw_data.py`, `chapter_02/capture_ch02.py`, `chapter_02/analyze_ch02.py`, `chapter_02/run_lab_l02.py` | RAW black/white normalization (`normalize`), nonnegative shot/read-noise fit (`fit_noise`), 16-bit CFA TIFF/DNG decoder, real Android 17 PTC/FPN capture & analysis, and Lab L02 runner |
| **Ch 03** — From RAW to Image: An Interpretable ISP | `chapter_03/isp.py`, `chapter_03/capture_ch03.py`, `chapter_03/analyze_ch03.py`, `chapter_03/run_lab_l03.py` | Bilinear CFA demosaicing (`demosaic`), sRGB encoding (`encode_srgb`), stage-inspectable minimal ISP (`process`), real Android 17 multi-stream capture & hardware NR/Edge ablation, and Lab L03 runner |
| **Ch 04** — Autofocus and Imaging Control | `chapter_04/autofocus.py`, `chapter_04/control.py`, `chapter_04/capture_ch04.py`, `chapter_04/analyze_ch04.py`, `chapter_04/run_lab_l04.py` | Gradient-energy CDAF metric (`focus_score`), full/coarse-to-fine search, parabolic vertex, `LENS_STATE` settling gate, real Android 17 focus-sweep & VCM step capture/analysis, and Lab L04 runner |
| **Ch 05** — Auto Exposure and Dynamic Scenes | `chapter_05/ae_control.py`, `chapter_05/capture_ch05.py`, `chapter_05/analyze_ch05.py`, `chapter_05/run_lab_l05.py` *(+ `chapter_04/control.py`)* | Time-priority AE allocation (`allocate_time_priority`), log-smoothed delayed AE loop (`simulate_ae_loop`), real Android 17 AE metering/lock/flicker capture & analysis, and Lab L05 runner |
| **Ch 06** — Automatic White Balance and Color Science | `chapter_06/awb.py`, `chapter_06/color.py`, `chapter_06/capture_ch06.py`, `chapter_06/analyze_ch06.py`, `chapter_06/run_lab_l06.py` | Valid-mask Gray-World & Neutral-ROI AWB (`estimate_gains`), angular error, log-domain temporal smoothing with occlusion hold, 3×3 CCM fit (`fit_ccm`), real Android 17 Camera2 AWB preset/manual capture & analysis, and Lab L06 runner |
| **Ch 07** — Image Quality Evaluation & Tuning | `chapter_07/iqa_tuning.py`, `chapter_07/evaluation.py`, `chapter_07/capture_ch07.py`, `chapter_07/analyze_ch07.py`, `chapter_07/run_lab_l07.py` | Frozen `CH07-L07-V1` six-configuration sweep, clipped-linear `11×11` SSIM, Pareto filter, paired 12-scene bootstrap (`evaluation.py`), real Android 17 Camera2 ISO/ISP capture & analysis, and Lab L07 runner |
| **Ch 08** — HDR Imaging and Tone Mapping | `chapter_08/hdr.py`, `chapter_08/registration.py`, `chapter_08/motion.py`, `chapter_08/capture_ch08.py`, `chapter_08/analyze_ch08.py`, `chapter_08/run_lab_l08.py` | Linear radiance fusion (`fuse`), invalid-sample masks, reference fallback, shared alignment (`estimate`, `remap`), tile motion, real Android 17 9-stop HDR bracket capture & analysis, and Lab L08 runner |
| **Ch 09** — Low-Light Imaging & Multi-Frame Denoising | `chapter_09/burst.py`, `chapter_09/capture_ch09.py`, `chapter_09/analyze_ch09.py`, `chapter_09/run_lab_l09.py` *(+ `chapter_08/registration.py`, `chapter_08/motion.py`)* | Same-exposure burst reconstruction (`reconstruct`), 4000-trial correlation-limited noise tests (`noise_trials`), auto-probed real Android 17 low-light burst capture & analysis (`1/N`, bias floor, `4× short vs 1× long`, `N_eff`), and Lab L09 runner |
| **Ch 10** — Multi-Camera Calibration, Depth & Fusion | `chapter_10/depth.py`, `chapter_10/capture_ch10.py`, `chapter_10/analyze_ch10.py`, `chapter_10/run_lab_l10.py`, `common/android_app/` (`Ch10MultiCamRunner.java`) *(+ `chapter_08/registration.py`, `chapter_18/data_pack.py`)* | Rectified stereo matching (`match`, `stereo`), L/R consistency, depth uncertainty (`depth_from_disparity`), simultaneous Camera2 dual-physical capture (`Wide+UW`, `Wide+Tele`), sync-skew & zoom-seam analysis, and Lab L10 runner |
| **Ch 11** — Portraits, Depth of Field & Bokeh | `chapter_11/portrait.py`, `chapter_11/capture_ch11.py`, `chapter_11/analyze_ch11.py`, `chapter_11/run_lab_l11.py` | Two-layer alpha-masked background blur (`masked_blur`, `render`), depth-to-radius mapping (`radius_from_depth`), temporal alpha smoothing, real Android 17 `f/1.68` optical DoF focus-sweep & halo analysis, and Lab L11 runner |
| **Ch 12** — Video Stabilization & Temporal Consistency | `chapter_12/video.py`, `chapter_12/capture_ch12.py`, `chapter_12/analyze_ch12.py`, `chapter_12/run_lab_l12.py`, `common/android_app/` (`Ch12VideoRunner.java`) *(+ `chapter_08/registration.py`, `chapter_08/motion.py`)* | Translation trajectories, causal/noncausal smoothing (`smooth_path`), largest valid common crop (`common_crop`), real Android 17 30 fps Camera2 + 396 Hz gyro capture (`OIS/EIS OFF` vs. `PREVIEW_STABILIZATION`, pan, foreground pull), clock-offset audit, and Lab L12 runner |
| **Ch 13** — Image and Video Super-Resolution | `chapter_13/sr.py`, `chapter_13/capture_ch13.py`, `chapter_13/analyze_ch13.py`, `chapter_13/run_lab_l13.py` *(+ `chapter_14/learning.py`, `chapter_18/data_pack.py`)* | `2×` forward degradation (`degrade`), patch assembly (`assemble`), linear phase fit (`fit_linear`), NumPy MLP backprop + Adam, real Android 17 linear-RAW SR/mismatch, Wide+Tele optical caveat, handheld multi-frame sub-pixel SR, and Lab L13 runner |
| **Ch 14** — Learning-Based ISP & Neural Imaging | `chapter_14/learning.py`, `chapter_14/capture_ch14.py`, `chapter_14/analyze_ch14.py`, `chapter_14/run_lab_l14.py` *(+ `chapter_03/isp.py`, `chapter_02/raw_data.py`)* | Learned nonlinear residual features (`learning.py`), real Android 17 paired 12-bit `GBRG` RAW exposure ladder (`ISO 50` clean ref + `ISO 400` `1.0/0.7/0.4×` + `ISO 3200`), Hybrid-45 vs. Packed-RAW MLP-1188, independent ablations, RAW contract-failure/illuminant audits, and Lab L14 runner |
| **Ch 15** — Mobile Imaging Systems & Budgets | `chapter_15/replay.py` *(+ `projects/project_systems.py`)* | Bounded owned-buffer lifecycle (`Buffer`), bounded-queue ledger (`Ledger`), and systems replay timing/memory budgets |
| **Ch 16** — Android Camera2 Applications in Practice | `chapter_16/capture_ch16.py`, `chapter_16/analyze_ch16.py`, `chapter_16/run_lab_l16.py`, `chapter_15/replay.py`, `common/android_app/` (`Ch16BenchRunner.java`) | Out-of-order `CaptureResult`/Image pairing (`Ledger`), real Android 17 multi-stream matrix, `REALTIME` arrival skew, `HardwareBuffer` zero-copy vs. CPU copy, `maxImages=3` exhaustion, and HDR/MFNR `captureBurst()` |
| **Ch 17** — Edge AI Deployment on Android | `chapter_17/export_imaging_models.py`, `chapter_17/run_qnn_snapdragon.py`, `chapter_17/analyze_ch17.py`, `chapter_17/run_lab_l17.py`, `chapter_17/android_qnn_bench/`, `chapter_17/deployment.py`, `chapter_17/native_conversion.py`, `chapter_17/native_backend.cpp` | PyTorch→ONNX `QuickSRNet-2×` & `LowLightUNet` static QDQ (`W8A8`/`W8A16`), on-device Snapdragon ORT `1.29.0` + QNN `2.42.0` (`CPU` / `Adreno 622 QNN GPU` / `HTP V81` boundary), fallback surgery, and 45 s thermal profiling |
| **Ch 18** — Emerging Topics, Research & Integrated Design *(XR, Wearables, AV, Physical AI — conceptual synthesis, no chapter lab)* | `chapter_18/data_pack.py` *(shared utility used by Ch 10, Ch 13 & Appendix A `projects/`)* | Versioned reproducible data-pack utility supporting earlier chapters and Appendix A integrated project runners |

## Classification by Integrated Project (Appendix A)

- **P01 (Explainable Teaching Camera):** `chapter_02/raw_data.py`, `chapter_02/sensor.py`, `chapter_03/isp.py`, `chapter_06/color.py`, `chapter_07/evaluation.py`
- **P02 (HDR or Night-Burst Fusion):** `chapter_08/hdr.py`, `chapter_09/burst.py`, `chapter_08/registration.py`, `chapter_08/motion.py`, `projects/project_core.py`
- **P03 (Camera Application & Edge Inference):** `chapter_15/replay.py`, `chapter_17/deployment.py`, `chapter_17/native_conversion.py`, `chapter_17/native_backend.cpp`, `projects/project_systems.py`, `common/android_app/`
- **P04 (Research Reproduction & Improvement):** `chapter_13/sr.py`, `chapter_14/learning.py`, `chapter_07/evaluation.py`, `chapter_18/data_pack.py`
