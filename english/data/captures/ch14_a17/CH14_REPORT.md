# Chapter 14 Real-Device Learning-Based ISP Report (`ch14_a17`)

- **Device:** Android 17 phone, Camera `0`, `4080×3064` (`12.50 MP`) 12-bit `GBRG` RAW (`bl=255.82`, `wl=4095`, `span=3839.2`, `WB=[1.907, 1.0, 1.965]`, locked focus `2.461 D`, zero saturated pixels).
- **Paired Exposure Ladder:** `4×` `ISO 50 / 32.75 ms` averaged clean linear target + Phone Teacher ISP JPEG; `ISO 400` `1.0×/0.7×/0.4×` (`4.08 / 2.86 / 1.62 ms`); `ISO 3200 / 0.51 ms` noisy RAW stress test.

## 1. Held-Out Test ROI PSNR (dB vs. 4× ISO 50 Clean Linear RGB)

| Eval Shot | ROI | Trad. `B(u)` | Hybrid-45 Base | Hybrid `η=0` | Hybrid No-Aug | Packed Lin-37 | Packed MLP-1188 | Packed Frozen-W1 |
|---|---|---|---|---|---|---|---|---|
| `14A_exp0p7_iso400` | `color_patches` | 33.14 | 36.73 | 36.87 | 38.05 | 38.57 | **36.94** | 35.15 |
| `14A_exp0p7_iso400` | `neutral_gray` | 33.63 | 38.54 | 38.54 | 38.98 | 39.83 | **41.17** | 35.81 |
| `14A_exp0p7_iso400` | `checker_edges` | 31.33 | 36.73 | 36.74 | 36.36 | 37.95 | **39.79** | 33.14 |
| `14A_exp0p7_iso400` | `woven_fabric` | 36.06 | 40.97 | 41.07 | 40.78 | 42.71 | **43.29** | 38.17 |
| `14A_noisy_iso3200` | `color_patches` | 25.65 | 31.81 | 31.82 | 30.32 | 33.71 | **34.33** | 27.91 |
| `14A_noisy_iso3200` | `neutral_gray` | 26.19 | 32.56 | 32.53 | 30.98 | 34.30 | **35.62** | 28.63 |
| `14A_noisy_iso3200` | `checker_edges` | 24.23 | 30.73 | 30.69 | 28.68 | 32.37 | **34.04** | 26.52 |
| `14A_noisy_iso3200` | `woven_fabric` | 27.94 | 33.94 | 33.94 | 32.66 | 35.79 | **36.07** | 30.36 |

## 2. RAW Contract Failures & Cross-Illumination Transfer (`color_patches`, Packed MLP-1188)

| Condition | MSE | PSNR (dB) | RGB Mean Bias `(R, G, B)` |
|---|---|---|---|
| Matched GBRG Contract | `0.000202` | **36.94** | `(-0.0009, +0.0012, -0.0149)` |
| New Light [1.6,0.8,0.6] + Meta | `0.000204` | **36.91** | `(-0.0009, +0.0012, -0.0149)` |
| New Light [1.6,0.8,0.6] No Meta (Ex. 14-12) | `0.020887` | **16.80** | `(+0.1414, -0.0551, -0.1595)` |
| Wrong Bayer Phase (+1px BGGR, Ex. 14-3) | `0.030261` | **15.19** | `(+0.1721, -0.0882, +0.1471)` |
| Wrong Black Level (b=0 vs 256, Ex. 14-4) | `0.176990` | **7.52** | `(+0.4794, +0.3200, +0.4417)` |

## 3. Full-Resolution 12.5 MP Memory Budget (Worked Ex. 14-13)
- Hybrid-45 weights: **`180 B`** (`101` total fixed+trainable = `404 B`); Packed MLP-1188 weights: **`4,752 B`** (`4.75 KB`).
- Full-resolution `4080×3064` (`12.50 MP`) 3-channel float32 output tensor: **`150.0 MB`** (`833,000×` larger than Hybrid-45 weights!); `64`-channel `3×3` conv tensor: **`3,200.3 MB`** (`3.20 GB`).
