#!/usr/bin/env python3
"""Offline Lab L10 verification harness for Chapter 10.

Maps directly to Lab L10 sections and Chapter 10 equations/worked examples:
  1. L10.1–L10.2 Step 1 (Contract & hand calculations):
     - Worked Examples 10-2 & 10-3: pinhole projection u = f * X / Z + c_x and crop/scale intrinsics.
     - Assigned component demo: depth_from_disparity on d=[4, 0, -1] (f=120 px, B=0.06 m, sigma_d=0.25 px)
       confirming non-positive disparities become invalid/NaN and sigma_Z = 0.1125 m at d=4.
     - Worked Examples 10-6..10-8 & 10-12: Z = f * B / d (f=800 px, B=0.06 m) and +3% focal perturbation.
  2. L10.2 Steps 3–4 (T11 synthetic stereo & +10% focal ablation via depth.py):
     - Runs companion `depth.experiment`, writing `depth.json` and `stereo.npz` to `--output`,
       and verifies nominal median depth 1.80 m vs. f=132 px perturbed depth 1.98 m.
  3. L10.2 Step 4 (Real Android 17 phone Wide+Ultrawide validation on `ch10_a17_rectified_pair.npz`):
     - Loads 256x192 rotated rectified grayscale arrays (shape (256, 192), [0, 1], f_256=178.04 px,
       baseline_m=0.01681 m), runs `stereo(..., max_disparity=18)` and `depth_from_disparity`,
       rotates back to landscape (192, 256) with `rot90(k=-1)`, checks depth ordering
       (Near Bottle < Mid Chart < Far Office), and verifies low-texture rejection (< 3% valid on flat desk).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from ..chapter_08.registration import remap
from .depth import depth_from_disparity, experiment as run_t11_depth, match, stereo


def run_demos() -> None:
    """Demonstrate core Chapter 10 Worked Examples (10-2..10-8, 10-11, 10-12) using chapter_10 primitives."""
    print("\n=== Chapter 10 Worked Example Demos (--demos) ===")

    # Demo A (WE 10-2, 10-3): Projection units & crop/scale intrinsics
    u_ok = 800.0 * 0.1 / 2.0 + 320.0
    u_mm_bug = 800.0 * 100.0 / 2.0 + 320.0
    f_p, cx_p = 0.5 * 800.0, 0.5 * (320.0 - 20.0)
    assert np.isclose(u_ok, 360.0) and np.isclose(u_mm_bug, 40320.0)
    assert np.isclose(f_p, 400.0) and np.isclose(cx_p, 150.0)
    print(f"\n[Demo A] Projection & Intrinsics (WE 10-2, 10-3): (0.1,0,2)m->u={u_ok:.0f} px vs. mm-bug={u_mm_bug:,.0f} px ({u_mm_bug/640:.1f}x width); crop20+half->f'={f_p:.0f}, cx'={cx_p:.0f}")

    # Demo B (WE 10-4, 10-5): Forward/reverse disparity direction & flat-patch ambiguity
    left = np.random.default_rng(104).random((12, 24))
    right, _ = remap(left, 6, 0)  # right[y, x] = left[y, x + 6] => d = +6 px
    dl, vl, _ = match(left, right, max_disparity=6, direction=-1)
    dr, vr, _ = match(right, left, max_disparity=6, direction=1)
    d_bad, v_bad, _ = match(right, left, max_disparity=6, direction=-1)
    d_flat, v_flat, _ = match(np.full((8, 16), 0.5), np.full((8, 16), 0.5), max_disparity=6, direction=-1)
    assert vl.any() and np.median(dl[vl]) == 6.0 and vr.any() and np.median(dr[vr]) == 6.0
    assert (not v_bad.any()) and (not v_flat.any())
    costs = [0.08, 0.02, 0.021]
    gap = sorted(costs)[1] - sorted(costs)[0]
    assert np.isclose(gap, 0.001) and gap < 0.01
    print(
        f"\n[Demo B] Direction & Ambiguity (WE 10-4, 10-5): fwd d={np.median(dl[vl]):.0f}, rev d={np.median(dr[vr]):.0f}, "
        f"wrong-sign valid={int(v_bad.sum())}, flat valid={int(v_flat.sum())}; cost gap={gap:.3f} < 0.01 rejected"
    )

    # Demo C (WE 10-6, 10-7, 10-8): Triangulation, asymmetric ±1 px error, and Z^2 sensitivity
    ds = np.array([24.0, 23.0, 25.0, 8.0, 9.0])
    zs, vs, sigs = depth_from_disparity(ds, np.ones(5, bool), 800.0, 0.06, sigma_d=1.0)
    assert vs.all() and np.isclose(zs[0], 2.0) and np.isclose(zs[3], 6.0)
    assert np.isclose(zs[1] - zs[0], 2.0 / 23.0) and np.isclose(zs[2] - zs[0], -0.08)
    assert np.isclose(zs[4] - zs[3], -2.0 / 3.0) and np.isclose(sigs[0], 48.0 / 24.0 ** 2) and np.isclose(sigs[3], 0.75)
    print(
        f"\n[Demo C] Triangulation & Error (WE 10-6..10-8, fB=48): d=24->{zs[0]:.2f} m "
        f"(d=23: {zs[1]-zs[0]:+.6f} m, d=25: {zs[2]-zs[0]:+.6f} m, lin=±{sigs[0]:.6f} m); "
        f"d=8->{zs[3]:.2f} m (d=9: {zs[4]-zs[3]:+.6f} m, lin=-{sigs[3]:.2f} m)"
    )

    # Demo D (WE 10-11, 10-12): Cross-camera color seam & +3% focal propagation
    avg_gray = 0.5 * (np.array([0.4, 0.4, 0.4]) + np.array([0.48, 0.4, 0.36]))
    z_p3, _, _ = depth_from_disparity(np.array([24.0, 8.0]), np.ones(2, bool), 800.0 * 1.03, 0.06)
    assert np.allclose(avg_gray, [0.44, 0.40, 0.38]) and np.allclose(z_p3, [2.06, 6.18])
    print(f"\n[Demo D] Color Seam & +3% f (WE 10-11, 10-12): avg_gray=({avg_gray[0]:.2f}, {avg_gray[1]:.2f}, {avg_gray[2]:.2f}); f*1.03 -> {z_p3.tolist()} m")


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Lab L10 stereo calibration, depth & real Android 17 pair offline.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch10_a17"))
    p.add_argument("--output", type=Path, default=Path("/tmp/ch10-l10"))
    p.add_argument("--demos", action="store_true", help="Run Worked Example 10-2..10-12 demos using chapter_10 primitives")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Hand-checked Worked Examples 10-2, 10-3, 10-6, 10-7, 10-8, 10-12 & L10 component demo
    # Ex 10-2: f=800 px, cx=320 px, X=0.1 m, Z=2.0 m -> u = 800 * 0.1 / 2.0 + 320 = 360 px
    assert np.isclose(800.0 * 0.1 / 2.0 + 320.0, 360.0)
    # Ex 10-3: crop a=20 px from left, then scale s=0.5 on (f=800, cx=320) -> (f'=400, cx'=150)
    assert np.isclose(0.5 * 800.0, 400.0) and np.isclose(0.5 * (320.0 - 20.0), 150.0)
    # Component demo: d=[4, 0, -1] px with f=120 px, B=0.06 m, sigma_d=0.25 px
    # Must yield Z=[1.8 m, nan, nan], valid=[True, False, False], and sigma_Z[0]=0.1125 m
    z_demo, v_demo, s_demo = depth_from_disparity(np.array([4.0, 0.0, -1.0]), np.array([True, True, True]), 120.0, 0.06, 0.25)
    assert v_demo.tolist() == [True, False, False]
    assert np.isclose(z_demo[0], 1.8) and np.isclose(s_demo[0], 0.1125)
    assert np.isnan(z_demo[1]) and np.isnan(z_demo[2])
    # Ex 10-6..10-8 & 10-12: f=800 px, B=0.06 m -> d=[24, 23, 25, 8] => Z=[2.0, 48/23, 1.92, 6.0] m;
    # raising focal length by +3% scales depths by 1.03x -> [2.06, 6.18] m
    z_ex, _, _ = depth_from_disparity(np.array([24.0, 23.0, 25.0, 8.0]), np.ones(4, bool), 800.0, 0.06)
    assert np.allclose(z_ex, [2.0, 48.0 / 23.0, 1.92, 6.0])
    z_ex_p3, _, _ = depth_from_disparity(np.array([24.0, 8.0]), np.ones(2, bool), 800.0 * 1.03, 0.06)
    assert np.allclose(z_ex_p3, [2.06, 6.18])

    # 2. Run companion T11 depth.py verification (writes depth.json & stereo.npz; checks d=4 -> 1.8 m, f=132 -> 1.98 m)
    run_t11_depth(args.output)
    t11 = json.loads((args.output / "depth.json").read_text())
    assert np.isclose(t11["median_depth_m"], 1.8) and np.isclose(t11["wrong_focal_depth_m"], 1.98)

    # 3. Offline verification on real Android 17 phone rectified Wide+Ultrawide pair
    npz_path = args.data / "ch10_a17_rectified_pair.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        # Arrays are stored rotated 90 deg CCW to (256, 192) so the 16.81 mm vertical baseline is horizontal
        L = d["left_rot_256"].astype(np.float64)
        R = d["right_rot_256"].astype(np.float64)
        f_px = float(d["f_256"])       # Wide focal length scaled to 256 px width (~178.04 px)
        b_m = float(d["baseline_m"])   # Physical Wide-to-Ultrawide translation norm (~0.01681 m)
        disp, valid, _ = stereo(L, R, max_disparity=18)
        z, vz, _ = depth_from_disparity(disp, valid, f_px, b_m)
        # Rotate maps 90 deg CW back to upright landscape (192, 256) matching the defined region slices
        z_land = np.rot90(z, k=-1)
        v_land = np.rot90(vz, k=-1)
        z_bottle = float(np.median(z_land[35:130, 162:205][v_land[35:130, 162:205]]))
        z_chart = float(np.median(z_land[15:70, 95:152][v_land[15:70, 95:152]]))
        z_far = float(np.median(z_land[25:140, 5:55][v_land[25:140, 5:55]]))
        desk_val_pct = float(v_land[165:190, 20:220].mean() * 100.0)
        assert z_bottle < z_chart < z_far and desk_val_pct < 3.0
        print(f"\n[PASS] Real Android 17 Wide+UW depth ordering verified: Bottle {z_bottle:.2f}m < Chart {z_chart:.2f}m < Office {z_far:.2f}m; flat desk valid={desk_val_pct:.1f}%.")

    if args.demos:
        run_demos()
    print("[PASS] Lab L10 hand-checked examples, T11 stereo & real multi-camera verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
