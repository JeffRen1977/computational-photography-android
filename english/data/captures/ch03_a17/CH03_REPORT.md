# Chapter 03 Real-Device Interpretable ISP & Hardware Ablation Report (`ch03_a17`)

- **Device:** `Android 17 phone (API 37)` (`4080×3064` `12-bit GBRG` `RAW_SENSOR` + `DNG` + `4080×3064` `JPEG` + `1280×720` `YUV_420_888`)
- **Locked Camera2 Color Contract:** `WB gains (R, G, B) = [1.9408, 1.0, 1.9572]`, `CCM row sums = [1.0, 1.0, 1.0]`

## 1. Teaching ISP Single-Setting Fault Diagnosis (`ch03_raw_crop_256.npz`, `256×256` Real RAW Crop)

| Fault Condition | First Difference Stage | Normalized RAW MAE | Camera RGB MAE | Balanced RGB MAE | Linear CCM MAE | Display sRGB MAE |
|---|---|---:|---:|---:|---:|---:|
| `wrong_black_512` | `normalized_mosaic` | 0.05808 | 0.05952 | 0.09898 | 0.11893 | 0.14441 |
| `wrong_phase_GRBG` | `camera_rgb` | 0.00000 | 0.01256 | 0.02447 | 0.05840 | 0.09528 |
| `skip_wb_ccm` | `balanced_rgb` | 0.00000 | 0.00000 | 0.08033 | 0.08628 | 0.10284 |
| `skip_srgb_gamma` | `display_rgb` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.24849 |

## 2. Hardware ISP `NR` × `Edge` Ablation (`14.99 ms`, `ISO 200`, Locked WB/CCM)

| Condition | NR Mode | Edge Mode | Flat-Patch σ (DN) | Max Edge Grad (DN/px) | Overshoot (DN) | Undershoot (DN) | Texture σ (DN) | JPEG (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3B_nr_off_edge_off` | 0 | 0 | 2.75 | 63.09 | 1.07 | 0.63 | 33.30 | 3345.6 |
| `3B_nr_hq_edge_off` | 2 | 0 | 1.89 | 62.02 | 1.39 | 0.33 | 32.99 | 2788.7 |
| `3B_nr_off_edge_hq` | 0 | 2 | 2.40 | 75.43 | 2.60 | 0.45 | 38.96 | 3547.8 |
| `3B_nr_hq_edge_hq` | 2 | 2 | 1.83 | 76.49 | 2.59 | 0.45 | 38.99 | 3190.2 |

## 3. RAW Saturation vs. Linear Processing Over-Range (`ISO 200`, `512×512` Chart Crop)

| Shot | Exp (ms) | RAW Saturated (%) | WB Over-1 (%) | CCM Over-1 (%) | RAW-Valid Yet Over-1 (%) | CCM Negative (%) |
|---|---:|---:|---:|---:|---:|---:|
| `3C_iso200_20ms_clean` | 20.00 | 0.00% | 0.00% | 0.00% | 0.00% | 6.25% |
| `3C_iso200_60ms_overrange` | 59.99 | 25.65% | 51.31% | 51.47% | 25.82% | 5.11% |
