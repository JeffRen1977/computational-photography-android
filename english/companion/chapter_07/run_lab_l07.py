#!/usr/bin/env python3
"""Lab L07 offline & real-device IQA, constrained tuning, and bootstrap verification runner.

Maps the Chapter 7 evaluation pipeline and Lab L07 sections to executable checks:
  1. Synthetic 4-scene x 6-setting constrained parameter sweep (L07.1-L07.3, iqa_tuning.py):
     - Generates CH07-L07-V1 32x48x3 unclipped linear RGB scenes (dev_a, dev_b, val_a, val_b).
     - Applies the separable [1, 2, 1]/4 non-repeating mirror low-pass (Eq. 7-4, Ex. 7-9) and
       unsharp masking across s in {0, 1} x alpha in {0.0, 0.5, 1.0}.
     - Computes unclipped MSE / PSNR (MAX=1, Eqs. 7-1 & 7-2), clipped-linear 11x11 Gaussian
       SSIM (Eq. 7-3), edge excursion, and theoretical read count R (Eq. 7-6).
     - Selects the lowest dark-MSE candidate feasible on development scenes only (s1_a0.0),
       then checks independent validation (val_a texture_mse & val_b edge_excursion failures,
       Worked Example 7-10), writing <output>/l07/l07_synthetic.json.
  2. 12-scene paired bootstrap (L07.2, evaluation.py):
     - Evaluates 3x3 edge-replicated box smoothing vs. raw noisy input over 12 synthetic scenes
       (Eq. 7-5), demonstrating sign reversal between full-image MSE and edge-ROI MSE and
       writing <output>/bootstrap/evaluation.json.
  3. Real Android 17 phone (API 37) 12-bit linear RAW crop verification (L07.2):
     - Loads compact 128x192x3 linear RGB crops from ch07_a17_crops.npz (normalized to [0, 1]
       from 12-bit GBRG RAW after black-level subtraction and 2x2 Bayer-to-RGB binning).
     - Compares 10-frame mean-matched ISO 50 reference (ref_iso50_avg) against ISO 3200
       (obs_iso3200) under raw s0_a0.0, smoothed s1_a0.0, and sharpened s0_a1.0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .evaluation import experiment as run_t07_bootstrap, mse as eval_mse
from .iqa_tuning import lowpass_3x3_mirror, mse_psnr, pareto_nondominated, process_six_grid, run_l07_synthetic


def run_demos() -> None:
    """Reproduce core Chapter 7 Worked Examples (WE 7-1, 7-4, 7-5, 7-7, 7-8, 7-11) and contract checks."""
    print("\n=== Chapter 07 Worked Example Demos (--demos) ===")

    # Demo A — WE 7-1: Overall MSE conceals local text failure
    regions_after = [0.005] * 9 + [0.04]
    overall_after = float(np.mean(regions_after))
    assert abs(overall_after - 0.0085) < 1e-12
    print(f"  [WE 7-1] 9 regions 0.01->0.005, 1 text 0.01->0.04 (4x worse) | overall MSE 0.01->{overall_after:.4f} (looks better!)")

    # Demo B — WE 7-4: Same MSE (0.01) & PSNR (20.00 dB), different error layouts
    r75 = np.array([0.2, 0.2, 0.8, 0.8])
    a75 = np.array([0.3, 0.1, 0.9, 0.7])
    b75 = np.array([0.2, 0.2, 0.6, 0.8])
    ma, pa = mse_psnr(a75, r75, max_val=1.0)
    mb, pb = mse_psnr(b75, r75, max_val=1.0)
    assert abs(ma - 0.01) < 1e-12 and abs(mb - 0.01) < 1e-12
    assert abs(pa - 20.0) < 1e-9 and abs(pb - 20.0) < 1e-9
    print(f"  [WE 7-4] A: MSE={ma:.4f}, PSNR={pa:.2f} dB | B: MSE={mb:.4f}, PSNR={pb:.2f} dB (tied despite different spatial layout)")

    # Demo C — WE 7-5: Joint rescaling preserves PSNR (MAX=255 vs MAX=1)
    r8 = np.array([0.0, 64.0, 128.0, 255.0])
    x8 = np.array([0.0, 60.0, 130.0, 250.0])
    m255, p255 = mse_psnr(x8, r8, max_val=255.0)
    m1, p1 = mse_psnr(x8 / 255.0, r8 / 255.0, max_val=1.0)
    _, p_bad = mse_psnr(x8 / 255.0, r8 / 255.0, max_val=255.0)
    assert abs(m255 - 11.25) < 1e-12 and abs(p255 - p1) < 1e-12
    assert abs((p_bad - p1) - 20.0 * np.log10(255.0)) < 1e-9
    print(f"  [WE 7-5] 8-bit: MSE={m255:.2f}, PSNR={p255:.4f} dB | [0,1]: MSE={m1:.3e}, PSNR={p1:.4f} dB | wrong MAX=255 inflation={p_bad - p1:+.2f} dB")

    # Demo D — WE 7-7: 1-pixel shift penalty
    r78 = np.array([0.0, 0.0, 1.0, 1.0])
    x78 = np.array([0.0, 0.0, 0.0, 1.0])
    m78, p78 = mse_psnr(x78, r78, max_val=1.0)
    assert abs(m78 - 0.25) < 1e-12 and abs(p78 - 6.0206) < 1e-3
    print(f"  [WE 7-7] 1-px right shift: MSE={m78:.2f}, PSNR={p78:.4f} dB (MAX=1)")

    # Demo E — WE 7-8: Mirror vs. replicated boundary
    sig = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    y_mirror = float(lowpass_3x3_mirror(sig)[0, 0])
    y_edge = float((0.0 + 2.0 * 0.0 + 1.0) / 4.0)
    assert abs(y_mirror - 0.5) < 1e-12 and abs(y_edge - 0.25) < 1e-12
    print(f"  [WE 7-8] [0,1,0] with [1,2,1]/4 at index 0: mirror={y_mirror:.2f} vs edge-replicate={y_edge:.2f}")

    # Demo F — WE 7-11: Pareto nondominance & empty feasible set
    pts = [("A", 0.01, 2.0), ("B", 0.008, 4.0), ("C", 0.012, 3.0)]
    nd = pareto_nondominated(pts)
    both_ok = [n for n, e, t in pts if e <= 0.009 and t <= 3.0]
    assert nd == ["A", "B"] and both_ok == []
    print(f"  [WE 7-11] nondominated={nd} (A dominates C) | feasible for (err<=0.009, t<=3 ms)={both_ok} (kept empty!)")

    # Contract check on evaluation.mse(): empty mask & shape mismatch raise ValueError
    raised = 0
    for args_bad in [
        (np.zeros((2, 2)), np.zeros((2, 3)), np.ones((2, 2), bool)),
        (np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2), bool)),
        (np.array([[np.nan, 0.0], [0.0, 0.0]]), np.zeros((2, 2)), np.ones((2, 2), bool)),
    ]:
        try:
            eval_mse(*args_bad)
        except ValueError:
            raised += 1
    assert raised == 3
    print(f"  [Contract] evaluation.mse() rejected {raised}/3 invalid inputs (shape mismatch, empty mask, NaN)")
    print("  [PASS] All Chapter 07 Worked Example demos verified.")


def main() -> int:
    p = argparse.ArgumentParser(description="Run Lab L07 synthetic tuning, paired bootstrap, and real Android 17 RAW checks.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch07_a17"), help="Directory containing ch07_a17_crops.npz")
    p.add_argument("--output", type=Path, default=Path("/tmp/ch07-l07"), help="Output directory for l07/ and bootstrap/ JSON reports")
    p.add_argument("--demos", action="store_true", help="Run reproducible Chapter 7 Worked Example demos (WE 7-1, 7-4, 7-5, 7-7, 7-8, 7-11)")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Frozen 4-scene x 6-setting L07 sweep + validation failure retention (Sec 7.5.3 / Ex. 7-11).
    # Writes <output>/l07/l07_synthetic.json with 24 rows (4 scenes x 6 settings; 5 ROIs as columns).
    l07 = run_l07_synthetic(args.output / "l07")
    assert l07["selected_candidate"] == "s1_a0.0"
    assert all(not vc["passed"] for vc in l07["validation_checks"]), "Both val_a and val_b must retain failures"

    # 2. 12-scene paired bootstrap (T07, evaluation.py).
    # Note: evaluation.py uses a 3x3 box filter with replicated borders (not iqa_tuning's [1,2,1]/4 mirror filter).
    # Writes <output>/bootstrap/evaluation.json with paired 95% bootstrap intervals for full image vs. edge ROI.
    run_t07_bootstrap(args.output / "bootstrap")

    # 3. Real Android 17 phone (API 37) 12-bit RAW crop verification (ISO 3200 denoising vs. sharpening).
    # Arrays in ch07_a17_crops.npz have shape (128, 192, 3), dtype float32 -> cast to float64 linear RGB in [0, 1].
    crops = args.data / "ch07_a17_crops.npz"
    if crops.exists():
        d = np.load(crops)
        ref = d["ref_iso50_avg"].astype(np.float64)   # 10-frame mean-matched ISO 50 low-noise empirical reference
        noisy = d["obs_iso3200"].astype(np.float64)   # Single-frame ISO 3200 linear crop at equal exposure product
        _, p_raw = mse_psnr(noisy, ref)               # Unclipped linear PSNR (MAX=1.0): s0_a0.0 baseline
        sm, _ = process_six_grid(noisy, 1, 0.0)       # s=1, alpha=0.0: [1, 2, 1]/4 separable mirror smoothing
        sh, _ = process_six_grid(noisy, 0, 1.0)       # s=0, alpha=1.0: unsharp mask without pre-smoothing
        _, p_sm = mse_psnr(sm, ref)
        _, p_sh = mse_psnr(sh, ref)
        # Smoothing reduces ISO 3200 shot/read noise; unsmoothed sharpening amplifies high-frequency noise.
        assert p_sm > p_raw > p_sh, f"Expected smoothing to beat raw and sharpening on ISO 3200: {p_sm:.2f} > {p_raw:.2f} > {p_sh:.2f}"
        print(f"\n[PASS] Real Android 17 ISO 3200 RAW verified: s1_a0.0 ({p_sm:.2f} dB) > raw ({p_raw:.2f} dB) > s0_a1.0 ({p_sh:.2f} dB).")
        print("[PASS] Lab L07 synthetic + paired bootstrap + real-device verification PASSED.")
    else:
        print(f"\n[WARN] {crops} not found; synthetic & bootstrap checks passed. Capture via capture_ch07.py or download ch07_a17 from Google Drive.")

    if args.demos:
        run_demos()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
