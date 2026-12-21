#!/usr/bin/env python3
"""Lab L06 offline & real-device AWB/CCM verification runner.

Maps directly to Textbook Section 6.8 (Lab L06):
  - L06.1 & L06.2 Steps 1–4 (Synthetic Counterexamples & Temporal Hold): Invokes
    `awb.experiment` (`run_awb_synth`) to run the three baselines (`unit`, `gray_world`,
    `neutral_roi`) across the four 16x24x3 linear scenes (`neutral_rich`, `red_wall`,
    `mixed`, `saturated`) using the shared (0.01, 0.98) valid mask (Eq. 6-3), fixed WB + CCM
    stage z = M D x (Eq. 6-4), inverse-gain angular error (Eq. 6-5), and log-domain temporal
    smoothing with occlusion hold on frames 9–11 (Eq. 6-6), writing `awb.json`.
  - L06.2 (Linear 3x3 CCM Fitting): Invokes `color.experiment` (`run_ccm_synth`) to fit
    and evaluate a linear 3x3 CCM on 24 synthetic patches (`color.json`, `chart.npz`).
  - L06.2 / L06.3 (Real Android 17 12-bit GBRG RAW Black-Level Trap): Loads the committed
    96x128x3 linear RAW thumbnail (`ch06_a17_raw_thumb.npz`, derived from 4080x3064 GBRG
    RAW with black=256, white=4095) and compares Neutral-Desk ROI estimation with and
    without black-level subtraction against the phone's `auto_wb_gains`.

Usage (run from repository root):
    PYTHONPATH=english python3 -m companion.chapter_06.run_lab_l06 --data english/data/captures/ch06_a17 --output /tmp/ch06-l06
    PYTHONPATH=english python3 -m companion.chapter_06.run_lab_l06 --data english/data/captures/ch06_a17 --output /tmp/ch06-l06 --demos
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .awb import (
    FIXED_CCM,
    angular_error_deg,
    apply_wb_and_ccm,
    estimate_gains,
    experiment as run_awb_synth,
    make_synthetic_l06_scenes,
    valid_mask,
)
from .color import experiment as run_ccm_synth


def run_demos() -> None:
    """Reproduce core Chapter 6 Worked Examples (WE 6-4/6-9, 6-5/6-8, 6-7, 6-10/6-11, 6-12) and crosstalk."""
    print("\n=== Chapter 06 Worked Example Demos (--demos) ===")

    # Demo A — WE 6-4 & 6-9: Red-wall mean trap & sample duplication cannot fix bias
    red1 = np.array([[[0.96, 0.15, 0.105]]])
    red100 = np.tile(red1, (10, 10, 1))
    e1 = estimate_gains(red1, np.ones((1, 1), dtype=bool))
    e100 = estimate_gains(red100, np.ones((10, 10), dtype=bool))
    assert np.allclose(e1["gains"], e100["gains"], atol=1e-12)
    assert abs(e1["gains"][0] - 0.15625) < 1e-6 and abs(e1["gains"][2] - 10.0 / 7.0) < 1e-6
    print(f"  [WE 6-4/6-9] 1 px vs 100 px red wall -> identical wrong gains {tuple(round(v, 5) for v in e1['gains'])}")

    # Demo B — WE 6-5 & 6-8: Hand Gray-World gains + fixed CCM column-vector order
    gw_mean = np.array([[[0.20, 0.40, 0.25]]])
    g_est = estimate_gains(gw_mean, np.ones((1, 1), dtype=bool))["gains"]
    px = np.array([[[0.10, 0.20, 0.05]]])
    wb_ccm = apply_wb_and_ccm(px, g_est, FIXED_CCM)
    wb_px = wb_ccm["wb"][0, 0]
    z_px = wb_ccm["linear_z"][0, 0]
    assert np.allclose(g_est, [2.0, 1.0, 1.6], atol=1e-12)
    assert np.allclose(wb_px, [0.20, 0.20, 0.08], atol=1e-12)
    assert np.allclose(z_px, [0.20, 0.206, 0.068], atol=1e-12)
    print(f"  [WE 6-5/6-8] gains={tuple(round(v, 3) for v in g_est)} -> WB={tuple(round(v, 3) for v in wb_px)} -> CCM z={tuple(round(v, 3) for v in z_px)}")

    # Demo C — WE 6-7: Residual black-level offset alters channel ratios
    clean = np.array([[[0.20, 0.10, 0.05]]])
    offset = clean + 0.05
    g_clean = estimate_gains(clean, np.ones((1, 1), dtype=bool))["gains"]
    g_off = estimate_gains(offset, np.ones((1, 1), dtype=bool))["gains"]
    assert np.allclose(g_clean, [0.5, 1.0, 2.0], atol=1e-12)
    assert np.allclose(g_off, [0.6, 1.0, 1.5], atol=1e-12)
    print(f"  [WE 6-7] clean gains={tuple(round(v, 3) for v in g_clean)} vs +0.05 offset gains={tuple(round(v, 3) for v in g_off)}")

    # Demo D — WE 6-10 & 6-11: Two-illuminant conflict & clipped red irreversibility
    cards = np.array([[[0.48, 0.30, 0.21], [0.21, 0.30, 0.48]]])
    g_mix = estimate_gains(cards, np.ones((1, 2), dtype=bool))["gains"]
    left_wb = cards[0, 0] * g_mix
    right_wb = cards[0, 1] * g_mix
    assert abs(g_mix[0] - 0.30 / 0.345) < 1e-6 and abs(g_mix[2] - 0.30 / 0.345) < 1e-6
    clipped_red = min(1.0, 0.6 * 2.0) * 0.5
    assert abs(clipped_red - 0.5) < 1e-12
    print(f"  [WE 6-10/6-11] mixed g={tuple(round(v, 4) for v in g_mix)} -> L={tuple(round(v, 3) for v in left_wb)}, R={tuple(round(v, 3) for v in right_wb)} | clipped R=1.2->1.0 * 0.5 = {clipped_red:.1f} (<0.6)")

    # Demo E — WE 6-12: Inverse-gain illuminant angle vs. raw-gain mistake
    e_true = np.array([2.0, 1.0, 1.0])
    g_ideal = np.array([0.5, 1.0, 1.0])
    ang_correct = angular_error_deg(1.0 / g_ideal, e_true)
    ang_wrong = angular_error_deg(g_ideal, e_true)
    assert ang_correct < 1e-12 and ang_wrong > 30.0
    print(f"  [WE 6-12] angle(1/g, e)={ang_correct:.3f} deg vs WRONG angle(g, e)={ang_wrong:.2f} deg")

    # Contract & crosstalk check (Lab L06.3)
    empty_res = estimate_gains(px, np.zeros((1, 1), dtype=bool))
    assert empty_res["status"] == "NO_VALID_REGION" and empty_res["gains"] is None
    xt = make_synthetic_l06_scenes(crosstalk=True)["neutral_rich"]
    xt_est = estimate_gains(xt["obs"], valid_mask(xt["obs"], xt["clipped"]) & xt["neutral"])
    xt_ang = angular_error_deg(xt_est["est_illum"], xt["e_regions"]["left"])
    xt_mae = float(np.mean(np.abs(apply_wb_and_ccm(xt["obs"], xt_est["gains"])["linear_z"] - xt["ref_z"])))
    assert xt_ang > 0.5 and xt_mae > 0.0
    print(f"  [Crosstalk] neutral_roi under CROSSTALK_MATRIX -> angle={xt_ang:.2f} deg, linear_mae={xt_mae:.5f}, empty_mask status={empty_res['status']}")
    print("  [PASS] All Chapter 06 Worked Example demos verified.")


def main() -> int:
    p = argparse.ArgumentParser(description="Run Lab L06 AWB/CCM synthetic & real Android 17 RAW checks.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch06_a17"))
    p.add_argument("--output", type=Path, default=Path("/tmp/ch06-l06"))
    p.add_argument("--demos", action="store_true", help="Run reproducible Chapter 6 Worked Example demos and crosstalk check")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    # 1. Deterministic Chapter 06 synthetic counterexamples & temporal occlusion hold.
    #    Writes <output>/awb_synth/awb.json and <output>/ccm_synth/{color.json, chart.npz}.
    synth = run_awb_synth(args.output / "awb_synth")
    run_ccm_synth(args.output / "ccm_synth")

    # Verify red_wall Gray-World fails (>20 deg) while Neutral-ROI succeeds (<1e-6 deg),
    # and smoothed temporal adaptation (beta=0.5) takes more frames than direct (beta=1.0).
    by_sm = {(r["scene"], r["method"]): r for r in synth["scenes"]}
    assert by_sm[("red_wall", "gray_world")]["angle_left_deg"] > 20.0
    assert by_sm[("red_wall", "neutral_roi")]["angle_left_deg"] < 1e-6
    assert synth["temporal_occlusion"]["beta_0.5"]["adapted_frame"] > synth["temporal_occlusion"]["beta_1.0"]["adapted_frame"]

    # 2. Verify real 12-bit Android 17 RAW thumbnail (black-level offset trap + neutral desk vs gray-world).
    #    Arrays in ch06_a17_raw_thumb.npz:
    #      linear_rgb       : (96, 128, 3) float32, GBRG demosaiced to half-res RGB & normalized (raw - 256)/(4095 - 256)
    #      unsubtracted_rgb : (96, 128, 3) float32, raw / 4095 without black subtraction (retains ~0.0625 pedestal)
    #      auto_wb_gains    : (3,) float64, Camera2 [g_R, g_G, g_B] normalized to green=1
    thumb = args.data / "ch06_a17_raw_thumb.npz"
    if thumb.exists():
        d = np.load(thumb)
        lin = d["linear_rgb"].astype(np.float64)
        nobl = d["unsubtracted_rgb"].astype(np.float64)
        ref_wb = d["auto_wb_gains"].astype(np.float64)
        # Convert Camera2 gains g to reference illuminant direction e_ref = (1/g_R, 1, 1/g_B) for Eq. (6-5).
        e_ref = np.array([1.0 / ref_wb[0], 1.0, 1.0 / ref_wb[2]])
        H, W, _ = lin.shape
        # Neutral-desk ROI covers the lower-center gray desk region (rows 78%-96%, cols 15%-85%; 1602 px).
        desk = np.zeros((H, W), dtype=bool)
        desk[int(0.78 * H):int(0.96 * H), int(0.15 * W):int(0.85 * W)] = True

        est_ok = estimate_gains(lin, desk)
        est_bad = estimate_gains(nobl, desk)
        # Angles are differences from the phone's Camera2 AWB reference (not external ground truth).
        ang_ok = angular_error_deg(est_ok["est_illum"], e_ref)
        ang_bad = angular_error_deg(est_bad["est_illum"], e_ref)
        assert ang_ok < 5.0, f"Expected desk ROI with BL=256 within 5 deg, got {ang_ok}"
        assert ang_bad > 12.0, f"Expected missing black-level subtraction to collapse gains (>12 deg), got {ang_bad}"
        print(f"\n[PASS] Real Android 17 12-bit RAW verified: Desk ROI (BL=256) = {ang_ok:.2f} deg vs No-Black-Sub = {ang_bad:.2f} deg.")
        print("[PASS] Lab L06 synthetic + real-device verification PASSED.")
    else:
        print(f"\n[WARN] {thumb} not found; synthetic checks passed. Capture via capture_ch06.py or download ch06_a17 from Google Drive.")

    if args.demos:
        run_demos()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
