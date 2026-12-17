# Chapter 08 Real-Device HDR Exposure Bracket & Fusion Report

- **Device:** `<MANUFACTURER>` `<MODEL>` (`<DEVICE>`, Android `17` API `37`)
- **Capture Contract (`8A`):** 6 exposures spanning 9 stops (`2, 8, 32, 128, 512, 1024 ms`, 2 frames/exposure, locked `ISO 100`, locked AF & WB gains, 12-bit `GBRG` RAW `4080×3064`, `row_stride = 8192 B`, `black = 256`, `white = 4095`) plus single-frame `Auto-AE` (`8B`).

## Key Measured Results
1. **Coverage Complementarity (`Sec 8.1.2`):** Single-frame `Auto-AE` (`11.093 ms / ISO 251`) keeps only **`46.32%`** of pixels inside `(0.02, 0.99)` (`51.52%` dark, `2.17%` clipped). The 6-exposure union raises valid coverage to **`92.14%`** (`88.36%` with ≥2 overlapping exposures).
2. **Linearity & Clipping Collapse (`Eq 8-1`, `Ex 8-3`):** On the bright highlight ROI, linear 12-bit RAW `y/t` stays flat across `2–32 ms` (`0.01982` → `0.01997 /ms`) before collapsing once `128 ms` clips. Naive unmasked fusion across the 6 exposures underestimates clipped highlights by **`-42.99%`**. Meanwhile, sRGB JPEG fails linear `4×` scaling immediately.
3. **Normalized Shadow Noise & Precision Weights (`Sec 8.2.5`, `Ex 8-4`):** Merging `32–512 ms` reduces dark-ROI normalized noise `σ_L` by **`+8.60 dB`** with equal weights and **`+13.98 dB`** with empirical inverse-variance precision weights.
4. **Capture Span vs. Integration Time (`Sec 8.1.3`):** Consecutive `2 ms → 8 ms` Camera2 frames (`10 ms` exposure sum) are separated by **`127.3 ms`** in `SENSOR_TIMESTAMP`; the full 6-exposure sequence spans **`4153.5 ms`**.
5. **Alignment & Motion Fallback (`Sec 8.4.3`):** On both synthetic `hdr.py` (`motion`: `0.0198 → 0.0141 → 0.00099`) and real Android 17 `32/128 ms` RAW (`0.010641 → 0.007096 → 0.00218`), global alignment plus per-pixel reference fallback eliminates both shift blur and moving-object ghosting.
6. **Tone-Map Color Ratio Preservation (`Ex 8-10`):** In bright regions (`u ∈ [4, 8)`), per-channel Reinhard `T(u)` distorts linear `R/G` channel ratios by **`9.1%`**, whereas luminance-scaled Reinhard keeps drift at **`0.1%`**.
