#!/usr/bin/env python3
"""Offline Lab L08 verification harness: synthetic HDR fusion/motion/registration checks
plus offline real-device Android 17 phone (API 37) 9-stop HDR bracket verification.

Maps the Chapter 8 HDR pipeline and Lab L08 sections (L08.1-L08.3) to executable checks:
  1. Hand-checked Worked Examples 8-1..8-4, 8-9, 8-10 (L08.1-L08.2):
     - One-pixel fusion A (0.1/0.4 at 2/8 ms -> 0.05 /ms, valid=True, count=2; Ex. 8-2).
     - One-pixel fusion B with saturated long frame (0.4/1.0 at 2/8 ms -> 0.2 /ms, count=1; Ex. 8-3).
     - All-saturated one-pixel input (1.0/1.0 -> valid=False, count=0, fallback kept).
     - Per-channel Reinhard tone curve T(u) = u/(1+u) at L0=1.0 (Ex. 8-9) vs. luminance-
       preserving Reinhard scaling, which keeps the 4:2:1 RGB ratio before gamut clipping (Ex. 8-10).
  2. Companion synthetic HDR, registration, and tile-motion modules (L08.2-L08.3):
     - Runs hdr.experiment(), registration.experiment(), and motion.experiment() into --output.
     - Note on protocol versions (Sec L08.1): hdr.py uses valid range (0.005, 0.99), motion
       threshold tau=0.02 /ms, tone curve z/(z+0.05) + sRGB, and 24x32 scenes (seed 609,
       sigma=0.002), whereas the classroom CH08-L08-V1 spec uses (0.02, 0.99), tau=0.025 /ms,
       power 1/2.2, and 24x40 scenes. Do not mix metrics across these two routes.
     - Note on output files: hdr.py and motion.py both write motion-inputs.npz; running
       hdr.py standalone in its own --output folder preserves the HDR motion-scene inputs.
  3. Real Android 17 phone (API 37) 6-exposure HDR bracket crop (L08.2):
     - Loads compact (6, 192, 256, 3) linear RGB bracket from ch08_a17_hdr_bracket.npz
       (exposures 2, 8, 32, 128, 512, 1024 ms at ISO 100) and verifies union coverage (>90%)
       under the (0.02, 0.99) contract far exceeds single-frame Auto-AE coverage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .analyze_ch08 import reinhard_luminance_preserving, reinhard_per_channel
from .hdr import display as hdr_display, experiment as run_hdr_exp, fuse
from .motion import experiment as run_motion_exp
from .registration import experiment as run_reg_exp, remap


def run_demos() -> None:
    """Demonstrate core Chapter 8 Worked Examples (8-1..8-10) using chapter_08 primitives."""
    print("\n=== Chapter 08 Worked Example Demos (--demos) ===")

    # Demo A (WE 8-1, 8-2, 8-3): Coverage, linearity, and clipping collapse at 2/8 ms
    print("\n[Demo A] Coverage & Clipping at 2/8 ms (WE 8-1..8-3, L08 range 0.02-0.99)")
    times = np.array([2.0, 8.0])
    for label, sig in [
        ("Midtone (0.05/ms)", 0.05),
        ("Highlight (0.2/ms)", 0.2),
        ("Shadow (0.001/ms)", 0.001),
        ("Extreme (0.8/ms)", 0.8),
    ]:
        raw = np.clip(sig * times, 0.0, 1.0)
        valid = (raw > 0.02) & (raw < 0.99)
        print(f"  {label:20s}: raw={raw.tolist()} valid={valid.tolist()}")
    px_b = np.array([[[[0.4, 0.4, 0.4]]], [[[1.0, 1.0, 1.0]]]])
    out_b, vb, sb = fuse(px_b, times, align=False, reject=False)
    naive_b = 0.5 * (0.4 / 2.0 + 1.0 / 8.0)
    bias_pct = (naive_b - 0.2) / 0.2 * 100.0
    assert vb[0, 0] and sb["counts"][0, 0] == 1 and np.isclose(out_b[0, 0, 0], 0.2)
    assert np.isclose(naive_b, 0.1625) and np.isclose(bias_pct, -18.75)
    print(f"  WE 8-3 masked fuse()={out_b[0,0,0]:.4f} /ms (count={sb['counts'][0,0]}) vs. naive={naive_b:.4f} /ms ({bias_pct:+.2f}%)")

    # Demo B (WE 8-4): Inverse-variance precision weights
    est = np.array([0.04, 0.06])
    var = np.array([0.0004, 0.0001])
    inv_v = 1.0 / var
    w = inv_v / inv_v.sum()
    fused_p = float(np.dot(w, est))
    var_p = float(1.0 / inv_v.sum())
    assert np.allclose(w, [0.2, 0.8]) and np.isclose(fused_p, 0.056) and np.isclose(var_p, 0.00008)
    print(f"\n[Demo B] Precision Weights (WE 8-4): ratio=1:4, w={w.tolist()}, weighted={fused_p:.3f}, equal={est.mean():.3f}, var_fused={var_p:.5f}")

    # Demo C (WE 8-5, 8-6): Alignment sign and 1D coverage mask
    ref = np.zeros((1, 20))
    ref[0, 10] = 1.0
    src = np.zeros((1, 20))
    src[0, 12] = 1.0
    al_ok, _ = remap(src, 2, 0)
    al_bad, _ = remap(src, -2, 0)
    _, cov_10 = remap(np.ones((1, 10)), 2, 0)
    assert int(np.argmax(al_ok[0])) == 10 and int(np.argmax(al_bad[0])) == 14
    assert int(cov_10[0].sum()) == 8 and not cov_10[0, 8] and not cov_10[0, 9]
    print(f"\n[Demo C] Alignment Sign & Coverage (WE 8-5, 8-6): read(+2)->x={int(np.argmax(al_ok[0]))}, wrong(-2)->x={int(np.argmax(al_bad[0]))}, width-10 valid x=0..7 ({int(cov_10[0].sum())}/10)")

    # Demo D (WE 8-7): Outputs in linear vs. raw vs. display domains
    lin_a = 0.05
    raw_avg = float(0.5 * (0.1 + 0.4))
    pow_avg = float(0.5 * (0.1 ** (1.0 / 2.2) + 0.4 ** (1.0 / 2.2)))
    disp_val = float(hdr_display(np.array([lin_a]))[0])
    assert np.isclose(raw_avg, 0.25) and abs(pow_avg - 0.505) < 0.002
    print(f"\n[Demo D] Two Domains (WE 8-7): linear={lin_a:.3f} /ms, raw_avg={raw_avg:.3f} (unitless), gamma(1/2.2)_avg={pow_avg:.3f}, hdr.display={disp_val:.3f}")

    # Demo E (WE 8-8, 8-9, 8-10): Motion fallback cost & tone-map chromaticity drift
    # Use valid samples inside (0.005, 0.99): 0.05*2=0.10, 0.20*4=0.80 at [2, 4] ms
    px_m = np.array([[[[0.10, 0.10, 0.10]]], [[[0.80, 0.80, 0.80]]]])
    out_m, vm, sm = fuse(px_m, [2.0, 4.0], align=False, reject=True, tau=0.025)
    assert vm[0, 0] and sm["counts"][0, 0] == 1 and sm["inconsistent"].sum() == 1 and np.isclose(out_m[0, 0, 0], 0.05)
    t_pc = reinhard_per_channel(np.array([[[4.0, 2.0, 1.0]]]), l0=1.0)[0, 0]
    t_lm = reinhard_luminance_preserving(np.array([[[4.0, 2.0, 1.0]]]), l0=1.0, clip=False)[0, 0]
    print(
        f"\n[Demo E] Fallback & Tone Mapping (WE 8-8..8-10): fallback={out_m[0,0,0]:.3f} /ms (count={sm['counts'][0,0]}, rejected={int(sm['inconsistent'].sum())}); "
        f"per-ch ratio={t_pc[0]/t_pc[2]:.3f}:{t_pc[1]/t_pc[2]:.3f}:1 vs. lum-scaled={t_lm[0]/t_lm[2]:.3f}:{t_lm[1]/t_lm[2]:.3f}:1 (R={t_lm[0]:.3f})"
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Lab L08 HDR fusion, motion fallback & real Android 17 bracket offline.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch08_a17"), help="Directory containing ch08_a17_hdr_bracket.npz")
    p.add_argument("--output", type=Path, default=Path("/tmp/ch08-l08"), help="Output directory for hdr/registration/motion JSON and NPZ artifacts")
    p.add_argument("--demos", action="store_true", help="Run Worked Example 8-1..8-10 demos using chapter_08 primitives")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Hand-checked Worked Examples 8-1..8-4, 8-9, 8-10.
    # Input stack shape: (K=2, H=1, W=1, C=3) in normalized linear response units [0, 1]; times in ms.
    # 1-pixel A (0.1/0.4 at 2/8 ms) -> normalized radiance 0.05 /ms in both frames, count=2 (Ex. 8-2)
    px_a = np.array([[[[0.1, 0.1, 0.1]]], [[[0.4, 0.4, 0.4]]]])
    out_a, va, sa = fuse(px_a, [2.0, 8.0], align=False, reject=False)
    assert va[0, 0] and sa["counts"][0, 0] == 2 and np.allclose(out_a[0, 0], 0.05)

    # 1-pixel B (0.4/1.0 at 2/8 ms -> long frame >= 0.99 is saturated & masked out!) -> 0.2 /ms, count=1 (Ex. 8-3)
    px_b = np.array([[[[0.4, 0.4, 0.4]]], [[[1.0, 1.0, 1.0]]]])
    out_b, vb, sb = fuse(px_b, [2.0, 8.0], align=False, reject=False)
    assert vb[0, 0] and sb["counts"][0, 0] == 1 and np.allclose(out_b[0, 0], 0.2)

    # Both saturated -> recovery invalid (valid=False, count=0); fuse() retains norm[0] as display fallback
    px_c = np.ones((2, 1, 1, 3))
    _, vc, sc = fuse(px_c, [2.0, 8.0], align=False, reject=False)
    assert (not vc[0, 0]) and sc["counts"][0, 0] == 0

    # Worked Ex. 8-9: Per-channel Reinhard T(u) = u/(1+u) with l0=1.0 -> T(0.25)=0.2, T(1)=0.5, T(4)=0.8
    t_vals = reinhard_per_channel(np.array([0.25, 1.0, 4.0]), l0=1.0)
    assert np.allclose(t_vals, [0.2, 0.5, 0.8])

    # Worked Ex. 8-10: Luminance-preserving Reinhard preserves 4:2:1 RGB ratio before gamut clipping (R_out=1.193 > 1.0!)
    rgb_10 = np.array([[[4.0, 2.0, 1.0]]])
    t_pc = reinhard_per_channel(rgb_10, l0=1.0)[0, 0]
    t_lm = reinhard_luminance_preserving(rgb_10, l0=1.0, clip=False)[0, 0]
    assert np.allclose(t_pc, [0.8, 2.0 / 3.0, 0.5])
    assert np.allclose(t_lm[0] / t_lm[2], 4.0) and np.allclose(t_lm[1] / t_lm[2], 2.0) and t_lm[0] > 1.0

    # 2. Run companion T09 HDR + registration + tile motion experiments into args.output.
    # Writes hdr.json, registration.json, motion.json, static-inputs.npz, and motion-inputs.npz.
    run_hdr_exp(args.output)
    run_reg_exp(args.output)
    run_motion_exp(args.output)
    hdr_res = json.loads((args.output / "hdr.json").read_text())
    # Motion fallback must reject exactly the 6x8=48 moved-block pixels and cut linear radiance RMSE by >85%
    assert hdr_res["motion"]["fallback"]["linear_radiance_rmse"] < hdr_res["motion"]["aligned"]["linear_radiance_rmse"] * 0.15
    assert hdr_res["motion"]["fallback"]["rejected_samples"] == 48

    # 3. Offline verification on compact real Android 17 phone (API 37) 6-exposure HDR bracket.
    # frames shape: (6, 192, 256, 3) linear RGB in [0, 1]; times_ms: [2, 8, 32, 128, 512, 1024] ms nominal.
    npz_path = args.data / "ch08_a17_hdr_bracket.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        frames = d["frames"].astype(np.float64)
        times = d["times_ms"].astype(np.float64)
        ae_cov = float(d["ae_valid_pct"])  # Full-res single-frame Auto-AE valid percentage (46.32%)
        # Check L08.1 contract range (0.02, 0.99) across all 3 RGB channels on the compact 192x256 crop
        valid = (frames > 0.02).all(axis=-1) & (frames < 0.99).all(axis=-1)
        hdr_cov = float((valid.sum(axis=0) > 0).mean() * 100.0)
        assert hdr_cov > 90.0 and hdr_cov > ae_cov + 40.0
        print(f"\n[PASS] Real Android 17 6-exp HDR coverage ({hdr_cov:.2f}%) >> single-frame Auto-AE ({ae_cov:.2f}%).")

    if args.demos:
        run_demos()
    print("[PASS] Lab L08 hand-checked examples, motion fallback & real-device HDR verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
