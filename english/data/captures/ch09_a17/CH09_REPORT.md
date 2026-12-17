# Chapter 09 Real-Device Low-Light Burst & Denoising Report

- **Device:** `<MANUFACTURER>` `<MODEL>` (`<DEVICE>`, Android `17` API `37`)
- **Capture Contract (`9A`):** 16-frame equal-exposure low-light burst (`ISO 3200 / 5.76 ms`), 2× equal-integration long frames (`ISO 800 / 23.058 ms`), and 4× empirical low-ISO reference (`ISO 50 / 368.974 ms`), all locked `AF=0.2555`, `WB=[2.035, 1, 1, 1.536]`, `NR=0`, `Edge=0`, `0.00%` saturation.

## Key Measured Results
1. **Pure Temporal `σ² / N` Scaling (`Eq. 9-2`):** Disjoint temporal variance on the dark ROI scales by **`1.00×` (`N=1`) → `1.99×` (`N=2`) → `3.98×` (`N=4`) → `7.99×` (`N=8`)**, matching ideal `1/N` within `0.5%`.
2. **Fixed Dark-Current / FPN Bias Floor (`Eq. 9-3`, `Ex. 9-5`):** Total dark-ROI MSE against the `ISO 50` reference slows from `+5.24 dB` (`N=1 → 4`) to `+9.22 dB` (`N=1 → 16`, `44.99 → 54.21 dB`) because of an irreducible floor **`b² = 1.924e-06` (`b = 0.00139`)** — including a `+0.00118` high-ISO dark-current offset in the red channel.
3. **Unclipped Linear Estimation (`Sec. 9.1.1`):** In the dark-navy red channel, **`8.27%`** of black-level-subtracted raw samples are `< 0.0`; clipping early to `≥ 0` introduces a **`+2.61%`** upward mean bias.
4. **Equal-Integration Test: 4 Short Frames vs. 1 Long Frame (`Sec. 9.1.5`):** On the bright fabric weave (shot-noise dominated), `N=4` short frames (`41.16 dB`) nearly tie `1×` long frame (`40.99 dB`). In deep shadows (read-noise dominated), `1×` long frame (`52.32 dB`) beats `N=4` short frames (`50.23 dB`) by **`+2.09 dB`** (1 readout vs. 4 readouts).
5. **Real-RAW Motion Fallback & Effective Frame Count (`Sec. 9.5`, `Ex. 9-9`):** On the 9-frame Android 17 `ISO 3200` burst with a moving foreground object, unscreened averaging cuts static MSE `8.44×` (`1.14e-4 → 1.35e-5`) while exploding motion MSE `301×` (`3.31e-2`), whereas `robust` (`τ=0.06`) keeps `N_eff = 8.99` on static fabric (`1.35e-5`) and falls back to `N_eff = 1.0` on the moving object (`1.10e-4`, `301×` ghost reduction).
6. **Real Device Span & Buffer Budget (`Sec. 9.6.3`):** Packed `RAW16` (`4080×3064`) requires `23.84 MiB/frame`: `N=4` spans `699.9 ms` (`95.4 MiB`), `N=9` spans `1833.1 ms` (`214.6 MiB`), and `N=16` spans `3366.3 ms` (`381.4 MiB`).
