# Chapter 06 Real-Device AWB & Color Science Report

- **Device:** `<MANUFACTURER>` `<MODEL>` (`<DEVICE>`, Android `17` API `37`)
- **Camera 0 RAW Contract:** `4080×3064` 12-bit `GBRG` (`row_stride = 8192 B` = `16 px` padding/row), `black = 256`, `white = 4095`

## Key Measured Results
1. **Linear RAW Invariance Across 15 AWB/Manual States:** Green channel CV = **`0.150%`** (`RAW_G = 0.1174–0.1179`), while hardware JPEG RGB shifts dramatically from `AUTO LOCK (0.573, 0.515, 0.475)` to `SHADE (0.767, 0.296, 0.013)`.
2. **Camera2 AWB Presets (`6B`):** `INCANDESCENT [1.492, 1, 2.380]`, `FLUORESCENT [2.155, 1, 2.368]`, `DAYLIGHT [2.177, 1, 1.599]`, `CLOUDY [2.230, 1, 1.540]`, `SHADE [2.475, 1, 1.335]`.
3. **Worked Example 6-13 Verified (`6C`):** Sub-unity `[0.625, 1.0, 1.0, 1.429]` applied without clamping (`JPG = (0.415, 0.609, 0.171)`); `1.6×` rescaled `[1.0, 1.6, 1.6, 2.286]` preserved chromaticity direction while raising JPEG brightness (`JPG = (0.528, 0.737, 0.262)`); `AUTO_OVERRIDE_TEST` (req `[2.8, 1, 1, 1]` with `AWB=AUTO`) was completely overridden to `[1.314, 1.0, 1.0, 2.473]`.
4. **Warm Wood-Wall & Black-Level Offset Trap on Real 12-bit RAW:** Neutral-Desk ROI (`BL=256`) gave `(1.213, 1.000, 2.690)` (`2.3°` vs. Auto-AWB), Whole-Frame Gray-World shifted to `(1.177, 1.000, 2.774)` (`3.33°`), and skipping black-level subtraction (`BL=0`) collapsed dark-desk gains to **`(1.048, 1.000, 1.198)` (`14.4°` error!)**.
5. **Cross-Sensor 3×3 CCM (Primary vs. Second Sensor):** Applying the second sensor's CCM directly to the primary sensor's linear WB patches yields transfer `RMSE = 0.2629` (vs. `1.26e-16` self-fit).
