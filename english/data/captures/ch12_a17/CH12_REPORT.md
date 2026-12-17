# Chapter 12 Real-Device Video Stabilization Report (`ch12_a17`)

- **Device:** Android 17 phone, Camera `0`, `640×480` lossless `I420` (`YUV_420_888`), locked `[30, 30]` fps, `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME`.
- **Gyroscope:** Hardware `Sensor.TYPE_GYROSCOPE` @ **`396.1 Hz`** on shared `CLOCK_BOOTTIME` clock.

## 1. Per-Clip Summary

| Clip | OIS / EIS | FPS (`Δt` ms) | Exp (ms) / ISO | RS Skew (ms) | Callback Lag (ms) | `J_2d` (`px²`) | Gyro–Optical `r_y` |
|---|---|---|---|---|---|---|---|
| `12A_static_off` | `0` / `0` | 29.993 (33.341) | 6.64 / 324 | 3.845 (8.03 µs/row) | 56.37 | **0.5208** | +0.9784 |
| `12B_pan_off` | `0` / `0` | 29.993 (33.341) | 9.96 / 126 | 3.845 (8.03 µs/row) | 58.31 | **0.2023** | +0.9951 |
| `12C_static_ois_eis` | `1` / `2` | 29.993 (33.341) | 33.25 / 57 | 3.845 (8.03 µs/row) | 80.35 | **0.0037** | +0.6035 |
| `12D_fg_motion_off` | `0` / `0` | 30.014 (33.318) | 11.10 / 181 | 3.845 (8.03 µs/row) | 60.26 | **186.2426** | +0.2162 |

## 2. Key Findings
- **Hardware OIS+EIS (`12C`) vs. Raw (`12A`):** Acceleration jitter `J_2d` drops **142.7×** (`0.5208 → 0.0037 px²`), gyro-to-image transfer gain drops **66.9%** (`548 → 181 px/rad`), while callback latency increases **+23.98 ms** (`56.37 → 80.35 ms`).
- **Pan Intent vs. Lag & Freeze (`12B`):** Centered 5-pt (`L=2`, `66.7 ms` lookahead) cuts `J_2d` by **77.6%** while retaining **98.9%** FoV (`638×476`) with zero steady lag; causal `a=0.10` (`0 ms`) cuts `J_2d` by **94.0%** but suffers **32.3 px** lag (`90.7%` FoV, intent RMSE `14.45 px`); complete freeze (`s=0`) hits `J=0` but loses **26.4%** FoV (`73.6%`) and destroys the pan (`87.60 px` RMSE).
- **Clock Synchronization (`12A`):** Peak gyro–optical correlation occurs at **`Δt = 0 ms`** (`r = 0.9784`) on `SENSOR_TIMESTAMP + exp/2 + skew/2`, dropping to **`r = 0.7284`** when naively paired with `callback_arrival_elapsed_ns` (`+50.6 ms`).
- **Foreground Majority Pull (`12D`):** Moving foreground hand (>40% area) + AF breathing (`2.96 → 7.69 D`) breaks both full-frame L1 (`r=-0.392`, end `-493.3 px`) and 70%-trimmed L1 (`r=-0.411`, end `-486.1 px`), whereas the 396 Hz gyro stays unaffected (`J=0.264 px²`).
- **Companion `video.py` Verification:** On real 18-frame `12A` checkerboard crop (`40×40`), `stabilize()` succeeds (`J: 0.875 → 0.028` causal / `0.027` lookahead-2, `90.25%` common crop); on `12A` blank cubicle trim, `registration.estimate()` rejects weak texture (`texture=0.00965 < 0.01`).
