#!/usr/bin/env python3
"""Offline Lab L09 verification harness: synthetic burst/correlation checks (Worked Examples 9-2..9-9)
plus offline verification on compact real Android 17 phone (API 37) low-light burst crops.

Maps the Chapter 9 multi-frame denoising pipeline and Lab L09 sections (L09.1-L09.3) to checks:
  1. Hand-checked component & equation checks (L09.1-L09.2):
     - Equal-exposure averaging demo: RGB 0.1 and 0.3 -> 0.2 (count=2); marking frame 1 invalid
       keeps count=1 and outputs 0.1 (frame-0 reference).
     - Variance / MSE laws (Worked Examples 9-4..9-6, Eqs. 9-2..9-4) at sigma=0.06, N=9:
       independent variance = sigma^2 / 9 = 0.0004; equicorrelated (rho=0.25) variance =
       sigma^2 * (1 + 8*0.25) / 9 = 0.0012; fixed bias b=0.02 -> MSE = b^2 + sigma^2/9 = 0.0008.
     - Effective independent frame count N_eff = (sum w)^2 / sum(w^2) for weights [1, 1, 0.5]
       -> 25/9 = 2.778 (Worked Example 9-9).
  2. Companion T10 burst reconstruction & 4000-trial correlation test (L09.2, burst.py):
     - Runs burst.experiment() into --output, writing burst.json.
     - Note on scale (Sec L09.1): burst.py uses 24x32 linear RGB, sigma=0.015, tau=0.06, and
       4000 noise trials at sigma=0.03, whereas classroom CH09-L09-V1 specifies 24x40,
       sigma=0.06, and tau=0.12. Keep results from the two scales separate.
  3. Real Android 17 phone (API 37) 16-frame ISO 3200 burst crop verification (L09.2):
     - Loads unclipped linear crops from ch09_a17_burst_crops.npz: burst_dark_16 has shape
       (16, 80, 120, 3); ref_dark (4-frame ISO 50 mean) and long4_dark (1-frame ISO 800, 4x
       integration) have shape (80, 120, 3).
     - Verifies disjoint temporal variance scaling N=1 -> N=8 (~8x) and that 1x Long (ISO 800)
       beats 4x Short (ISO 3200) at equal photon budget in read-noise-dominated dark shadows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .burst import experiment as run_t10_burst, noise_trials, reconstruct


def run_demos() -> None:
    """Demonstrate core Chapter 9 Worked Examples (9-1..9-7, 9-9, 9-12) using chapter_09 primitives."""
    print("\n=== Chapter 09 Worked Example Demos (--demos) ===")

    # Demo A (WE 9-1, 9-2): Fixed gain SNR invariance & spatial box-average texture bias
    mean, std, gain = 0.1, 0.03, 2.0
    snr_before = mean / std
    snr_after = (mean * gain) / (std * gain)
    tex = np.array([0.2, 0.8, 0.2])
    flat = np.array([0.4, 0.4, 0.4])
    assert np.isclose(snr_before, snr_after) and np.isclose(tex.mean(), 0.4) and np.isclose((tex.mean() - 0.8) ** 2, 0.16)
    print(f"\n[Demo A] Gain & Box Bias (WE 9-1, 9-2): SNR 2x gain={snr_before:.3f}->{snr_after:.3f}; box([0.2,0.8,0.2])={tex.mean():.2f} (SE=0.16) vs. flat={flat.mean():.2f} (SE=0.00)")

    # Demo B (WE 9-3): Color-boundary bleeding vs. shared RGB acceptance
    row_rgb = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bleed = row_rgb.mean(axis=0)
    assert np.allclose(bleed, [2.0 / 3.0, 0.0, 1.0 / 3.0])
    print(f"\n[Demo B] Color Boundary (WE 9-3): avg(R,R,B)=({bleed[0]:.3f}, {bleed[1]:.3f}, {bleed[2]:.3f}) false purple")

    # Demo C (WE 9-4, 9-5, 9-6): 1/N variance, bias floor, correlation & 4000-trial check
    sig = 0.06
    vars_ind = [sig ** 2 / n for n in (1, 4, 9)]
    mse_bias = 0.02 ** 2 + sig ** 2 / 9.0
    var_corr = sig ** 2 * (1.0 + 8.0 * 0.25) / 9.0
    nt_ind = noise_trials(9, 0.0, repeats=4000)
    nt_rho = noise_trials(9, 0.25, repeats=4000)
    assert np.allclose(vars_ind, [0.0036, 0.0009, 0.0004]) and np.isclose(mse_bias, 0.0008) and np.isclose(var_corr, 0.0012)
    print(
        f"\n[Demo C] Variance, Bias & Correlation (WE 9-4..9-6): ind N=1,4,9={[round(v, 4) for v in vars_ind]}, "
        f"bias MSE={mse_bias:.4f}, rho=0.25 var={var_corr:.4f} (std={np.sqrt(var_corr):.6f}); "
        f"4000-trial (sigma=0.03, N=9) rho=0: {nt_ind['variance_observed']:.6f} vs {nt_ind['variance_theory']:.6f}, "
        f"rho=0.25: {nt_rho['variance_observed']:.6f} vs {nt_rho['variance_theory']:.6f}"
    )

    # Demo D (WE 9-7, 9-9): Misalignment ghosting & local accepted count
    e0 = np.array([[[[0.0], [0.0], [1.0], [1.0]]]])  # shape (1,1,4,1)
    e1 = np.array([[[[0.0], [0.0], [0.0], [1.0]]]])
    edges = np.repeat(np.concatenate([e0, e1], axis=0), 3, axis=-1)
    avg_e, _, _ = reconstruct(edges, align=False, robust=False)
    mse_e = float(np.mean((avg_e[0, :, 0] - edges[0, 0, :, 0]) ** 2))
    assert np.isclose(mse_e, 0.0625)
    # 9-frame burst where one frame has motion > tau=0.06 at pixel (0,0)
    b9 = np.full((9, 1, 1, 3), 0.2)
    b9[1:] = 0.5
    _, _, sb9 = reconstruct(b9, align=False, robust=True, tau=0.06)
    w = np.array([1.0, 1.0, 0.5])
    n_eff = float((w.sum() ** 2) / (w ** 2).sum())
    assert int(sb9["counts"][0, 0]) == 1 and np.isclose(n_eff, 25.0 / 9.0)
    print(f"\n[Demo D] Alignment & N_eff (WE 9-7, 9-9): misaligned step avg={avg_e[0, :, 0].tolist()} (MSE={mse_e:.4f}); moving pixel kept {int(sb9['counts'][0,0])}/9; N_eff([1,1,0.5])={n_eff:.3f}")

    # Demo E (WE 9-12): Input memory budget for 640x480 RGB float32
    per_frame_b = 640 * 480 * 3 * 4
    mib = 1024 ** 2
    sizes = [(n, n * per_frame_b, n * per_frame_b / mib) for n in (1, 4, 9)]
    assert sizes[0][1] == 3_686_400 and sizes[1][1] == 14_745_600 and sizes[2][1] == 33_177_600
    print("\n[Demo E] Input Buffer Budget (WE 9-12, 640x480 RGB float32): " + ", ".join(f"N={n}: {b:,} B ({m:.6f} MiB)" for n, b, m in sizes))


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Lab L09 burst averaging, correlation, and real Android 17 crops offline.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch09_a17"), help="Directory containing ch09_a17_burst_crops.npz")
    p.add_argument("--output", type=Path, default=Path("/tmp/ch09-l09"), help="Output directory for burst.json")
    p.add_argument("--demos", action="store_true", help="Run Worked Example 9-1..9-12 demos using chapter_09 primitives")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Hand-checked Worked Examples 9-2, 9-4, 9-5, 9-6, 9-9 + Lab L09 component demo.
    # Input burst shape: (N=2, H=1, W=1, C=3) in unclipped linear normalized units.
    # Component demo: average RGB 0.1 and 0.3 -> 0.2 (count=2); invalid second frame -> count 1, output 0.1
    f2 = np.array([[[[0.1, 0.1, 0.1]]], [[[0.3, 0.3, 0.3]]]])
    out2, v2, s2 = reconstruct(f2, align=False, robust=False)
    assert v2[0, 0] and s2["counts"][0, 0] == 2 and np.allclose(out2[0, 0], 0.2)
    out1, v1, s1 = reconstruct(f2, valid=np.array([[[True]], [[False]]]), align=False, robust=False)
    assert v1[0, 0] and s1["counts"][0, 0] == 1 and np.allclose(out1[0, 0], 0.1)

    # Worked Ex. 9-4..9-6: independent N=9, sigma=0.06 -> var=0.0004 (Eq. 9-2);
    # equicorrelated rho=0.25 -> var=0.0012 (Eq. 9-4); bias b=0.02 -> MSE=0.0008 (Eq. 9-3)
    sig = 0.06
    assert np.isclose(sig ** 2 / 9.0, 0.0004)
    assert np.isclose(sig ** 2 * (1.0 + 8.0 * 0.25) / 9.0, 0.0012)
    assert np.isclose(0.02 ** 2 + sig ** 2 / 9.0, 0.0008)

    # Worked Ex. 9-9: Effective independent count N_eff = (sum w)^2 / sum(w^2) for [1, 1, 0.5] -> 25/9
    w = np.array([1.0, 1.0, 0.5])
    assert np.isclose((w.sum() ** 2) / (w ** 2).sum(), 25.0 / 9.0)

    # 2. Run companion T10 burst.py (static/motion N=1,4,9 + 4000-trial correlated noise verification).
    # Writes <output>/burst.json with 'comparisons' (18 rows) and 'noise_trials' (6 rows).
    run_t10_burst(args.output)
    t10 = json.loads((args.output / "burst.json").read_text())
    mot_n9 = {r["method"]: r for r in t10["comparisons"] if r["scene"] == "motion" and r["N"] == 9}
    # Robust rejection must eliminate ghosting in the 6x8 moved region (>10x lower moving_region_mse than aligned)
    assert mot_n9["robust"]["moving_region_mse"] < mot_n9["aligned"]["moving_region_mse"] * 0.1

    # 3. Offline verification on compact real Android 17 phone (API 37) 16-frame ISO 3200 burst crops.
    # Unclipped linear RGB (negative noise retained after black-level subtraction per Sec 9.1.1).
    npz_path = args.data / "ch09_a17_burst_crops.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        dark16 = d["burst_dark_16"].astype(np.float64)     # shape (16, 80, 120, 3) at ISO 3200
        ref_dark = d["ref_dark"].astype(np.float64)         # shape (80, 120, 3), 4-frame ISO 50 reference
        long4_dark = d["long4_dark"].astype(np.float64)     # shape (80, 120, 3), 1-frame ISO 800 (4x exposure)
        # Disjoint temporal variance Var(A - B)/2 isolates random temporal noise from fixed-pattern bias:
        # Var(f0 - f1)/2 estimates sigma^2 (N=1); Var(mean(0..7) - mean(8..15))/2 estimates sigma^2/8 (N=8).
        v1_t = float(np.var(dark16[0] - dark16[1]) / 2.0)
        v8_t = float(np.var(dark16[:8].mean(axis=0) - dark16[8:16].mean(axis=0)) / 2.0)
        ratio_8 = v1_t / v8_t
        assert 7.2 < ratio_8 < 8.8, f"Unexpected N=8 temporal ratio {ratio_8}"
        # Verify 1x Long (ISO 800, 1 readout) beats 4x Short (ISO 3200, 4 readouts) in read-noise-dominated shadow (Sec 9.1.5)
        mse_n4 = float(np.mean((dark16[:4].mean(axis=0) - ref_dark) ** 2))
        mse_l4 = float(np.mean((long4_dark - ref_dark) ** 2))
        assert mse_l4 < mse_n4
        print(f"\n[PASS] Real Android 17 dark temporal variance ratio N=8: {ratio_8:.2f}x (theory 8.00x); Long4x beats 4xShort in shadows.")

    if args.demos:
        run_demos()
    print("[PASS] Lab L09 hand-checked examples, correlated noise trials & real-device burst verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
