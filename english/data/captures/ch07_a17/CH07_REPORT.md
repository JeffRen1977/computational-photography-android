# Chapter 07 Real-Device IQA & Experimental Design Report

- **Device:** `<MANUFACTURER>` `<MODEL>` (`<DEVICE>`, Android `17` API `37`)
- **Empirical Reference (`7A`):** 10-frame mean-matched `ISO 50 / 120 ms` static linear 12-bit `GBRG` RAW (`ambient drift across burst = 8.50%`, explicitly normalized and documented per Sec 7.2.1).

## Key Measured Results
1. **Equal-Brightness ISO Sweep (`7B`, `E = 6000 ms·ISO`):** Overall linear RAW PSNR vs. 10-frame `ISO 50` reference drops monotonically from **`53.83 dB`** (`ISO 200`) → **`47.98 dB`** (`ISO 800`) → **`44.84 dB`** (`ISO 1600`) → **`41.59 dB`** (`ISO 3200`).
2. **Registration Shift Trap (Worked Example 7-7):** On the real `ISO 200` high-gradient edge ROI (`y:[576, 704), x:[1020, 1148)`), aligned PSNR is **`46.99 dB`**, dropping to **`46.48 dB`** with a 1-pixel horizontal shift and **`44.62 dB`** (`−2.38 dB`) with a 3-pixel shift.
3. **Six-Grid `(s, α)` Sweep on Real `ISO 3200` RAW:** `s1_a0.0` raises Dark-Desk PSNR from `44.03 dB` (`s0_a0.0`) to **`52.17 dB`**, while aggressive sharpening (`s0_a1.0`) degrades Dark-Desk PSNR to `39.1 dB`.
4. **Hardware ISP `NR × Edge` (`7C`, Fixed `ISO 1600 / 3.75 ms`, Worked Example 7-12):** Switching `OFF → FAST → HIGH_QUALITY` reduces JPEG dark-ROI std (`0.02358 → 0.02030 → 0.01989`), cuts JPEG bitrate **`2.45×`** (`3.68 → 1.50 MB`), and drops Laplacian variance **`10.7×`** (`7.50×10⁻⁴ → 0.70×10⁻⁴`) — demonstrating that raw sensor noise inflates no-reference gradient proxies!
5. **Lab L07 Frozen Selection & Paired Bootstrap:** Only `s1_a0.0` is feasible on `dev_a/dev_b` and fails independently on `val_a` (`texture_mse = 0.0147 > 0.009`) and `val_b` (`edge_excursion = 0.0641 > 0.06`). On 12 paired scenes (`evaluation.py`), `box3` lowers full-image MSE (`Δ > 0`) while hurting the edge ROI (`mean Δ = -0.00874`).
