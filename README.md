# *Computational Photography on Android Systems* — Companion Code & Datasets

Official companion code and real-device datasets for:

> **Computational Photography on Android Systems: Principles, Algorithms, and Mobile Imaging Practice**  
> By Jianfeng Ren

This repository contains the **MIT-licensed Python/Android companion code** (`english/companion/`) and the **CC BY 4.0 real-device metadata, compact arrays, and analysis summaries** (`english/data/`). Full RAW/DNG/JPEG/video archives for every chapter are hosted on Google Drive.

---

## 60-Second Quick Start

```bash
git clone https://github.com/JeffRen1977/computational-photography-android.git
cd computational-photography-android
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Every real-device lab can be verified offline without an Android phone using the committed compact arrays and metadata summaries (Chapters 1–17), or launched directly in your browser via **Google Colab** (CPU-only, zero extra installs):

- **All 17 Interactive Google Colab Notebooks (`L01`–`L17`):** see the one-click badge table in [`english/companion/README.md`](english/companion/README.md#interactive-google-colab-notebooks-labs-l01l17) (or open [Lab L01](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_01/lab_l01_colab.ipynb) right away).

Run two flagship labs right away:

```bash
# Chapter 3: Minimal Interpretable ISP & Stage-by-Stage Diagnosis on Real 12-bit GBRG RAW
PYTHONPATH=english python3 english/companion/chapter_03/run_lab_l03.py --data-dir english/data/captures/ch03_a17

# Chapter 8: Real-Device 6-Exposure Linear HDR Merge & Motion Fallback Verification
PYTHONPATH=english python3 -m companion.chapter_08.run_lab_l08 --data english/data/captures/ch08_a17 --output /tmp/ch08-l08
```

---

## Highlighted Real-Device Measurements

Every algorithm in the book is implemented from scratch in readable NumPy/Python and checked against Camera2 and on-device runtime measurements:

- **HDR Linear Fusion (Chapter 8, Android 17 phone):** Merging a 6-exposure RAW bracket raises well-exposed pixel coverage from **46.32%** (single Auto-AE frame) to **92.14%** (`ch08_a17`).
- **Low-Light Multi-Frame Trade-offs (Chapter 9, Android 17 phone):** Going from 9 to 16 burst frames yields only **+1.47 dB** additional gain—quantifying shot-noise limits vs. readout/motion cost (`ch09_a17`).
- **Zero-Copy Camera2 Memory (Chapter 16, Android 17 phone):** Obtaining a `4080×3064` `HardwareBuffer` handle takes **0.032 ms**, compared to **10.06 ms** for bulk buffer copy and **22.33 ms** for stride-packed CPU copy (`ch16_a17`).
- **On-Device Edge AI Deployment (Chapter 17, Snapdragon phone):** Comparing ORT CPU vs. QNN Adreno GPU (`120.0 dB` MSE cap, MAE `2.0×10⁻⁸`) and QNN HTP (`W8A8` quantization, fallback operator surgery, and sustained thermal throttling in `ch17_snapdragon`).

---

## Repository Structure, Chapters & Projects

- [`english/companion/README.md`](english/companion/README.md) — Full chapter-by-chapter module index (`chapter_01/` .. `chapter_18/`), Android Camera2 capture app (`common/android_app/`), and Appendix A projects (`P01`–`P04`).
- [`english/data/`](english/data/) — Committed real-device ledgers (`capabilities.json`, `capture_ledger.json`), compact `.npz` crops/pairs, CSV tables, and JSON summaries for offline lab replay.
- **Full Real-Device Google Drive Archives (CC BY 4.0):** <https://drive.google.com/drive/folders/1CbyfWABftmKnuwg_DgoEf7HD7EhR10Cx>  
  *(Each chapter folder in `english/data/captures/chNN_*/` also includes `DRIVE_BACKUP.json` with direct folder/archive IDs and SHA-256 checksums.)*

### Integrated Capstone Projects (Appendix A)
- **P01:** Explainable Teaching Camera (`project_core.py`, Chapters 2, 3, 6, 7)
- **P02:** HDR & Night-Burst Fusion (`project_core.py`, Chapters 8, 9)
- **P03:** Bounded-Queue Camera App & Quantized Edge Inference (`project_systems.py`, Chapters 15, 16, 17)
- **P04:** Reproducible Research Benchmark & Improvement (`chapter_13/sr.py`, `chapter_14/learning.py`, `chapter_07/evaluation.py`, `chapter_18/data_pack.py`)

---

## For Instructors

The textbook includes a complete curriculum package covering an 18-chapter syllabus, **17 labs (`L01`–`L17`)**, **4 capstone projects (`P01`–`P04`)**, homework sets with step-by-step solutions, and Midterm/Final exams (kept private outside this public repository for academic integrity).

University faculty considering course adoption can request a complimentary desk copy and verified instructor materials via your institutional `.edu` email.

---

## Licensing & Trademarks

- **Source Code:** MIT License ([`LICENSE`](LICENSE)).
- **Captured Datasets:** Creative Commons Attribution 4.0 International ([`english/data/LICENSE`](english/data/LICENSE)). Please cite as:  
  > Jianfeng Ren, *Computational Photography on Android Systems* companion datasets, 2026, licensed under CC BY 4.0.
- **Book Text & Figures:** Copyright © 2026 Jianfeng Ren. All rights reserved. Not licensed for redistribution.

See [`LICENSING.md`](LICENSING.md) for full details. Android is a trademark of Google LLC. Qualcomm, Snapdragon, Hexagon, and Adreno are trademarks of Qualcomm Incorporated. This project is independent and is not affiliated with, sponsored by, or endorsed by Google LLC or Qualcomm Incorporated.
