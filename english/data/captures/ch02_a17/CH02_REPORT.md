# Chapter 02 Real-Device Sensor & Noise Characterization Report (Android 17 Phone, API 37)

- **Device:** `Android 17 phone (API 37)` (`4080×3064`, `12-bit GBRG`, `black=256`, `white=4095`, `W=3839 DN`)
- **Optics & Readout:** `f = 6.90 mm`, `f/1.68`, rolling-shutter skew `= 15.53 ms` (`5.07 µs/row` across `3064` rows)
- **Dataset:** 33 full-resolution `RAW_SENSOR` frames (temporal pairs at ISO 100 & ISO 400, same-brightness triad up to ISO 1600, and an `N=8` FPN burst)

## 1. Photon Transfer Curve (PTC) — Measured vs. HAL `SENSOR_NOISE_PROFILE` (`Gb` phase)

| ISO | Clean ROIs | Measured K (DN/e⁻) | Read σ_r (DN / e⁻) | Est. FWC (e⁻) | Est. DR (dB) | Measured S / O (norm.) | HAL S / O (norm.) | Biased K w/ Clipped |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| 100 | 31 | 0.2906 | 2.41 / 8.29 | 13210 | 64.0 | `7.57e-05` / `3.94e-07` | `8.19e-05` / `1.99e-08` | 0.1272 |
| 400 | 31 | 1.1587 | 7.29 / 6.29 | 3313 | 54.4 | `3.02e-04` / `3.60e-06` | `3.17e-04` / `2.10e-07` | 0.4092 |

## 2. Same-Brightness, Different-Capture Triad (`white_patch`, `Gb` phase)

| Setting | Exposure (ms) | ISO | Mean − Black (DN) | Temporal σ (DN) | SNR (linear) | SNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| `2B_iso100_40ms` | 39.99 | 100 | 2419.25 | 26.266 | 92.10 | 39.29 |
| `2B_iso400_10ms` | 10.00 | 400 | 2379.41 | 53.381 | 44.57 | 32.98 |
| `2C_iso1600_2p5ms` | 2.49 | 1600 | 2357.28 | 117.499 | 20.06 | 26.05 |

## 3. Fixed-Pattern Noise vs. Random Temporal Noise (`ISO 400 @ 10 ms`, `N = 1, 2, 4, 8`)

| Frames Averaged (N) | Detrended Spatial Var (DN²) | Predicted σ²_temporal / N (DN²) | Residual FPN Var Floor (DN²) | Est. σ_FPN (DN) |
|---:|---:|---:|---:|---:|
| 1 | 3853.123 | 2790.541 | 1062.582 | 32.597 |
| 2 | 2403.594 | 1395.270 | 1008.323 | 31.754 |
| 4 | 1631.514 | 697.635 | 933.879 | 30.559 |
| 8 | 1325.204 | 348.818 | 976.387 | 31.247 |
