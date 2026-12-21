# Chapter 01 Real-Device Capture Report (Android 17 Phone, API 37)

## 1. Device & Camera2 Contract
- **Device:** Android 17 phone (API 37, serial `<DEVICE_SERIAL>`, device identifiers masked)
- **Camera 0 (BACK):** `FULL`, active array `4080 × 3064` (`[0, 0, 4080, 3064]`), CFA `GBRG`, black level `256`, white level `4095` (12-bit RAW, span `3839` DN)
- **Hardware Exposure Range:** `40,852` ns (0.0409 ms) to `16,000,000,684` ns (16000.00 ms)
- **Hardware Sensitivity Range:** ISO `24`–`6023` (max analog `376`) | Lens: `6.90` mm, `f/1.68` | Manual focus: `0.0`–`9.52` D
- **Auto-3A Warmup Baseline:** exposure `33.219` ms, ISO `50`, focus `3.126` D

## 2. Per-Frame Measurements (Experiments 1A, 1B, 1C)

| # | Shot | AE | Req Exp (ms) | Act Exp (ms) | Δ Exp (%) | Req ISO | Act ISO | RAW Mean | RAW Sat (%) | Patch SNR | JPEG Luma |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `1A_auto_baseline` | AUTO | AUTO | 6.632 | — | AUTO | 257 | 0.1027 | 0.00% | 30.8 | 157.6 |
| 2 | `1B_req_0p01ms_clamp_lo` | OFF | 0.010 | 0.041 | +305.60% | 50 | 50 | 0.0001 | 0.00% | 1.3 | 0.5 |
| 3 | `1B_req_1ms_iso50` | OFF | 1.000 | 0.994 | -0.63% | 50 | 50 | 0.0029 | 0.00% | 12.8 | 7.0 |
| 4 | `1B_req_5ms_iso50` | OFF | 5.000 | 4.989 | -0.22% | 50 | 50 | 0.0151 | 0.00% | 27.7 | 43.0 |
| 5 | `1B_req_10ms_iso50` | OFF | 10.000 | 9.998 | -0.02% | 50 | 50 | 0.0303 | 0.00% | 34.9 | 70.6 |
| 6 | `1B_req_20ms_iso50` | OFF | 20.000 | 19.996 | -0.02% | 50 | 50 | 0.0608 | 0.00% | 39.8 | 110.3 |
| 7 | `1B_req_50ms_iso50` | OFF | 50.000 | 49.990 | -0.02% | 50 | 50 | 0.1523 | 0.00% | 48.1 | 186.5 |
| 8 | `1B_req_500ms_iso50` | OFF | 500.000 | 499.983 | -0.00% | 50 | 50 | 0.8457 | 63.64% | 0.0 | 253.0 |
| 9 | `1C_exp_0p5x_iso_1x` | OFF | 5.000 | 4.989 | -0.22% | 100 | 100 | 0.0302 | 0.00% | 27.4 | 74.5 |
| 10 | `1C_exp_1p0x_iso_1x` | OFF | 10.000 | 9.998 | -0.02% | 100 | 100 | 0.0606 | 0.00% | 33.3 | 105.9 |
| 11 | `1C_exp_2p0x_iso_1x` | OFF | 20.000 | 19.996 | -0.02% | 100 | 100 | 0.1215 | 0.00% | 42.7 | 164.5 |
| 12 | `1C_exp_0p5x_iso_2x` | OFF | 5.000 | 4.989 | -0.22% | 200 | 200 | 0.0603 | 0.00% | 24.1 | 109.0 |

## 3. Key Observations Matching Chapter 01 Concepts
- **Section 1.6.5 & Table 1-6 (Requested vs. Actual Exposure & Line-Time Quantization):** Out-of-range low requests (`0.010 ms`) are silently clamped by the sensor HAL to `0.041 ms` (`+305.60%`), and even in-range requests (`1.000` or `5.000 ms`) return quantized multiples of the sensor row readout period (`0.994 ms`, `-0.63%`; `4.989 ms`, `-0.22%`). Because this sensor supports exposures up to `16,000 ms`, the `500 ms` request is honored without exposure clamping (`499.983 ms`), cleanly isolating sensor saturation from exposure clamping.
- **Equation (1-1) Linear Photon Collection & Highlight Saturation Rollover:** Across unsaturated `1B` exposures (`1–50 ms` at locked ISO 50, `0.00%` clipping), normalized RAW mean scales strictly linearly with actual exposure (`0.0029 → 0.0151 → 0.0303 → 0.0608 → 0.1523`, slope `0.00305 / ms`). At `500 ms`, `63.64%` of pixels clip at white level `4095`, rolling the full-frame mean over to `0.8457` instead of the `1.523` linear extrapolation.
- **Section 1.1.2 Exposure vs. Electronic Gain Trade-off:** Comparing Shot 10 (`10.00 ms`, ISO 100, RAW mean `0.0606`, uniform white-patch `G1` SNR `33.3`) against Shot 12 (`4.99 ms`, ISO 200, RAW mean `0.0603`, patch SNR `24.1`) shows matched brightness while halving photon collection lowers measured SNR by a factor of `1.384` (near `√2 ≈ 1.414`).

## 4. Visual Proofs
- Contact sheet: `ch01_comparison.png`
- Verification plots: `ch01_exp_verification.png`
- Full cryptographic provenance: `manifest_sha256.json`

## 5. Lab L01 Reference Values (Table 1-7)
Run `python3 english/companion/chapter_01/run_lab_l01.py`. It reads the `.raw16` frames when extracted and otherwise the bundled real scanline `ch01_l01_scanline.npz` (G1 row `750`, cols `[1180, 1308)`, raw DN for all 12 frames); both sources give identical numbers. Input `A` = `1B_req_1ms_iso50` (0.994 ms), reference `X` = `1B_req_50ms_iso50` × `0.01988`. Units: normalized linear RAW.

| Method | Flat-set MAE (Ω_f) | Edge-set MAE (Ω_e) | Full-scanline MAE | Flat-set residual std (Ω_f) |
|---|---:|---:|---:|---:|
| Input A | 0.000347 | 0.000167 | 0.000322 | 0.000431 |
| 3-sample avg B | 0.000217 | 0.000353 | 0.000232 | 0.000253 |
| 5-sample avg C | 0.000187 | 0.000600 | 0.000228 | 0.000200 |

The last column is `std(Z − X)` over the 104 samples of the 1D flat set Ω_f. It is a different quantity from `flat_patch_g1_std` in `ch01_summary.json`, which is the standard deviation of a 2D `32 × 32` white G1 patch (rows `740:772`, cols `1340:1372`) used in the Exp 1C audit.

- Scanline plot (A/B/C/X with Ω_f and Ω_e shaded): `lab_l01_scanline.png`
- Table 1-7 + Exp 1B/1C audit tables: `lab_l01_tables.md`
