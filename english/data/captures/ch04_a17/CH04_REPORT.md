# Chapter 04 Real-Device Autofocus & VCM Control Report (`ch04_a17`)

- **Device:** `Android 17 phone (API 37)` (`4080×3064` 12-bit `GBRG` `RAW_SENSOR` + `4080×3064` `JPEG`, manual `LENS_FOCUS_DISTANCE` `0.0–9.52 D`)
- **Hardware Auto-AF Converged Position:** `2.79 D` (locked onto farther printed chart plane, vertex `2.90 D`)
- **Dataset:** 65 frames (`1` auto-AF baseline, `14×4 = 56` focus sweep frames yielding `14` settled + `42` moving frames, `8` VCM step-jump frames)

## 1. Real-Device CDAF Search Comparison Across Fixed ROIs (`14` Settled Diopters)

| ROI / Stream | Strategy | Search Obs. | Peak Diopter (D) | Parabolic Vertex (D) | Separability | AF Decision State |
|---|---|---:|---:|---:|---:|---|
| Crosshair (Linear RAW) | Full scan | 14 | 3.00 | 2.90 | 0.910 | `LOCKED` |
| Crosshair (Linear RAW) | Coarse-to-fine | 10 | 3.00 | 2.90 | 0.910 | `LOCKED` |
| Near Object (Linear RAW) | Full scan | 14 | 5.00 | 4.94 | 0.732 | `LOCKED` |
| Near Object (Linear RAW) | Coarse-to-fine | 10 | 5.00 | 4.94 | 0.732 | `LOCKED` |
| White Patch (Linear RAW) | Full scan | 14 | 3.00 | 2.90 | 0.198 | `INSUFFICIENT_EVIDENCE` |
| Crosshair (HW-Sharpened JPEG) | Full scan | 14 | 3.00 | 2.96 | 0.992 | `LOCKED` |

## 2. Real VCM Actuator 2-Frame Optical Delay & Settling Trace (`9.49 D -> 3.00 D` Step Jump)

| Frame | Requested (D) | Returned `LENS_FOCUS_DISTANCE` (D) | `LENS_STATE` | Crosshair Score (×10⁴) | Near Obj. Score (×10⁴) | Interpretation |
|---:|---:|---:|---:|---:|---:|---|
| F57 | 9.50 | 9.49 | 0 | 0.416 | 0.117 | Settled start at 9.49 D |
| F58 | 3.00 | 3.00 | 1 | 0.415 | 0.115 | **Wait 1 (`MOVING`) — optically still at 9.49 D despite metadata echoing 3.00 D** |
| F59 | 3.00 | 3.00 | 1 | 0.419 | 0.116 | **Wait 2 (`MOVING`) — still optically at 9.49 D (2-frame optical delay)** |
| F60 | 3.00 | 3.00 | 1 | 5.008 | 0.276 | Frame 3 (`MOVING`) — arrived at 3.00 D with slight overshoot (+4.0%) |
| F61 | 3.00 | 3.00 | 0 | 4.813 | 0.279 | First `STATIONARY` frame — optically settled plateau |
