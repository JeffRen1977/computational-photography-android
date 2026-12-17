# Chapter 11 Real-Device Optical DoF, Layered Bokeh & Temporal Consistency Report

- **Device:** `<MANUFACTURER>` `<MODEL>` (`<DEVICE>`, Android `17` API `37`, Camera 0 `f/1.68`, `6.90 mm`)
- **Captures:** `11A` 8-diopter manual optical focus sweep (`0.256 D → 5.486 D`), `11B` simultaneous Wide+Ultrawide dual-physical pairs (`skew = [-0.653, -0.855, -3.911] ms`), and `11C` 7-frame stationary sequence.

## Key Measured Results
1. **Real `f/1.68` Optical DoF Role-Swap (`Worked Ex. 11-13`):** Sweeping `LENS_FOCUS_DISTANCE` cleanly separates all three depth layers:
   - **Far Office Whiteboard (`z ≈ 3.9 m`):** peaks at **`0.256 D`** (`LapVar = 25.53`) vs. `0.98` at `4.52 D` (**`26.1×`** swap).
   - **Mid Focus Chart (`z ≈ 0.33 m`):** peaks at **`3.002 D`** (`LapVar = 208.46`) vs. `1.55` at `0.26 D` (**`134.5×`** swap).
   - **Near Plush Bat (`z ≈ 0.22 m`):** peaks at **`4.519 D`** (`LapVar = 48.84`) vs. `0.7` at `0.26 D` (**`69.8×`** swap).
2. **Real Foreground Color-Bleed Halo (`Sec. 11.4`, `Worked Ex. 11-7`):** On the bright white focus chart immediately adjacent to the dark-brown bat (`6 px` boundary band, `r = 7 px` linear blur), **Naive Whole-Image Blur + Mask** drags chart luminance down by **`-15.5%`** (`MAE vs. optical f/1.68 = 0.0909`), whereas **`portrait.py` Normalized Layered Blur (`Eq. 11-3`)** reduces the luminance drop **`4.1×`** to **`-3.8%`** (`MAE = 0.0654`). Inside the hard bat interior, **`82.0%`** of foreground pixels (`32960` px) have zero background support (`den == 0`, `Worked Ex. 11-8`).
3. **Causal Temporal Alpha Smoothing (`Sec. 11.5`, `Worked Ex. 11-10 & 11-11`):** On the 7-frame real-bat boundary sequence, causal smoothing cuts static soft-edge jitter from **`0.214` → `0.075` (`β = 0.5`) → `0.032` (`β = 0.25`)**, while introducing exact moving-centroid lag of **`-0.984 px`** (`β = 0.5`, matching `0, −0.5, −0.75, −0.875, ...`) and **`-2.466 px`** (`β = 0.25`).
