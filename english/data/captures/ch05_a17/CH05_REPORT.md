# Chapter 05 Real-Device Auto Exposure & Dynamic Scene Report (Android 17 Phone)

- **Device:** `Android 17 phone (API 37)` (`28` full-resolution `RAW_SENSOR` + `JPEG` frames via standard Camera2 AE controls)
- **Auto-AE & AE-Lock (`5A`):** Converged at `16.65 ms / ISO 24` with `SENSOR_FRAME_DURATION = 33.3 ms` (`CONTROL_AE_STATE: 1 -> 3`, `CONTROL_AE_LOCK = 1`, full RAW `0.0634` -> `0.0634`).
- **Measured Scene Radiance Ratio (`5B`):** The white bedding is `5.07×` brighter than the dark chair back. The table lamp clips first (`7.4%` at `5 ms`, `96.5%` at `250 ms`); the sunlit curtain reaches `72.7%` saturation at `40 ms`; the white bedding reaches `83.8%` at `250 ms`.
- **Mains flicker (`5D`):** row time `5.07 µs`, so one 120 Hz period spans `1644` rows (`1.86` periods per frame). Row-ratio ripple against the `16.67 ms` frame: `1.99 ms` → `5.9%` p-p, `4.16 ms` → `3.9%` p-p, `8.31 ms` → `0.6%` p-p, `12.49 ms` → `1.3%` p-p.
- **Manual exposure step (`5E`):** request `10 -> 60 ms`; returned exposures `9.998, 59.988, 59.988, 59.988` ms, frame durations `33.33, 60.2, 60.2, 60.2` ms. White-region RAW `0.0603, 0.3593, 0.3595, 0.3588` (ratio `5.96×` for a `6×` exposure step). Frames `027` and `028` contain foreground movement over the lamp and dark regions; the white region is unaffected.

## 1. Equal Exposure Product Allocation (`5C`, `E = 4000 ms·ISO`)

| Setting | Exposure (ms) | Frame Duration (ms) | ISO | Full RAW Mean | Full JPEG Luma | White Patch Noise σ (DN) |
|---|---:|---:|---:|---:|---:|---:|
| `5B_iso100_040ms` | 40.0 | 40.2 | 100 | 0.3668 | 0.714 | 31.46 |
| `5C_alloc_10ms_iso400` | 10.0 | 33.3 | 400 | 0.3649 | 0.774 | 43.76 |
| `5C_alloc_5ms_iso800` | 5.0 | 33.3 | 800 | 0.3646 | 0.770 | 54.01 |

## 2. Closed-Loop Delayed AE Controller on Real Measured Radiances (`delay = 2`, Table 5-3)

| Controller Configuration | First Entry | Confirm Frame | Tail-5 Mean |Err| | Max +Overshoot | Highlight Clip (%) |
|---|---:|---:|---:|---:|---:|
| `smoothed_b0p5_delay2` | 23 | 25 | 0.21% | 0.0% | 0.0% |
| `direct_b1p0_delay2` | 11 | 13 | 0.00% | 0.0% | 0.0% |
| `bug_request_base_delay2` | 12 | None | 20.86% | 185.9% | 0.0% |
| `backlit_dark_target_0p18` | 15 | 17 | 0.04% | 0.0% | 0.0% |
| `backlit_dark_target_0p30` | 18 | 20 | 0.05% | 0.0% | 96.9% |
