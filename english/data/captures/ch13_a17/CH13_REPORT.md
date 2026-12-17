# Chapter 13 Real-Device Super-Resolution Report (`ch13_a17`)

- **Device:** Android 17 phone, Camera `0` (`13A` 4× averaged `4080×3064` 12-bit RAW + JPEG, simultaneous Wide+Telephoto `2048×1536`, and `13B` 60-frame handheld `1280×960` lossless `I420` burst @ `30.003` fps, `ISO 56`).

## 1. Single-Image 2× SR on Disjoint Linear-RAW Test ROIs (PSNR dB, MAX=1)

| Degradation | ROI | Nearest | Bilinear | Keys Bicubic | Linear-40 (`sr.py`) | T15 MLP-228 (`learning.py`) |
|---|---|---|---|---|---|---|
| `matched_blur_p00` | `text_strokes` | 32.79 | 34.34 | 34.91 | **35.85** | 35.84 |
| `matched_blur_p00` | `fine_texture` | 34.63 | 34.75 | 35.17 | **37.32** | 37.18 |
| `matched_blur_p00` | `step_edges` | 40.09 | 42.77 | 43.70 | **44.10** | 44.13 |
| `matched_blur_p00` | `flat_region` | 43.23 | 43.53 | 43.62 | **43.76** | 43.53 |
| `wrong_phase_p11` | `text_strokes` | 32.75 | 31.09 | 31.11 | **30.58** | 30.60 |
| `wrong_phase_p11` | `fine_texture` | 34.63 | 33.98 | 34.17 | **34.79** | 34.96 |
| `wrong_phase_p11` | `step_edges` | 40.11 | 38.44 | 38.52 | **37.41** | 37.44 |
| `wrong_phase_p11` | `flat_region` | 43.23 | 42.71 | 42.70 | **42.63** | 42.56 |
| `no_blur_alias` | `text_strokes` | 31.67 | 35.19 | 35.37 | **31.58** | 31.93 |
| `no_blur_alias` | `fine_texture` | 33.57 | 36.13 | 36.76 | **31.48** | 32.61 |
| `no_blur_alias` | `step_edges` | 39.25 | 43.62 | 43.92 | **39.36** | 39.75 |
| `no_blur_alias` | `flat_region` | 41.10 | 42.61 | 42.19 | **39.10** | 39.43 |
| `isp_srgb_jpeg` | `text_strokes` | 26.91 | 27.73 | 28.03 | **28.52** | 28.49 |
| `isp_srgb_jpeg` | `fine_texture` | 22.36 | 22.84 | 23.23 | **24.56** | 24.52 |
| `isp_srgb_jpeg` | `step_edges` | 28.67 | 32.30 | 33.78 | **34.56** | 34.65 |
| `isp_srgb_jpeg` | `flat_region` | 41.19 | 44.52 | 45.48 | **45.55** | 45.00 |

## 2. Multi-Frame Sub-Pixel SR (`13B_handheld_burst`, Printed Text ROI)
- Real handheld sub-pixel phases populate **4/4 quadrants** (`align_rmse = 0.304 lr-px` point-sampled / `0.165 lr-px` blurred).
- **Point-sampled (Worked Ex. 13-5):** Single-frame Bilinear `27.23 dB` → 4-frame Blind MF-SR **`30.26 dB`** (`+3.03 dB`) / Oracle **`32.70 dB`** (`+5.47 dB`).
- **Pre-blurred 3×3 (Worked Ex. 13-5 Transfer):** Gain shrinks to **`+0.49 dB`** (`26.55 → 27.04 dB`) because direct sub-pixel interleaving cannot invert pre-sampling blur.

## 3. Video Temporal Consistency & Compute Budget (Worked Ex. 13-9, 13-10, 13-12, 13-13)
- Centered 5-frame (`66.66 ms` lookahead): highest target PSNR (`28.62 dB`) and lowest motion-compensated flicker (`0.0247`); Frozen Frame 0 cheat has low raw diff (`0.000`) but collapses in target PSNR (`22.65 dB`) and exhibits high MC flicker against true motion (`0.0254`).
- `1280×720 → 2560×1440` RGB float32 payload: **`10.55 → 42.19 MiB`** (`4×`); Linear-40 (`33.18M` MACs): **`33.6 ms`** CPU; T15 MLP-228 (`191.69M` MACs): **`133.4 ms`** CPU.
