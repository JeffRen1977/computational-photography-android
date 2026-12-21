#!/usr/bin/env python3
"""Lab L05 real-device Auto Exposure & constrained closed-loop control harness.

Maps directly to Textbook Section 5.8 (Lab L05):
  - L05.1 / L05.2 Step 1 (Contract & AE Lock): Reads `ae-sweep.csv` (28 Android 17
    Camera2 frames, 12-bit GBRG RAW normalized via (DN - 256) / (4095 - 256) and
    BT.601 JPEG luma) to verify `5A_auto_ae_baseline -> 5A_ae_locked` (`CONTROL_AE_STATE`
    1 -> 3, `CONTROL_AE_LOCK` 0 -> 1) and the 33.33 ms (30 fps) `SENSOR_FRAME_DURATION` floor.
  - L05.2 Step 2 (Metering Domain & Equal-Product Allocation): Compares 20 -> 40 ms @ ISO 100
    brightness ratios across unclipped linear RAW (`dark_raw` 2.004x, `white_raw` 2.008x),
    clipped full-frame RAW (1.566x), and non-linear hardware JPEG (1.167x), plus backlight
    saturation at 150 ms and 250 ms and equal-product E = 4000 ms*ISO trade-offs (`5B_iso100_040ms`,
    `5C_alloc_10ms_iso400`, `5C_alloc_5ms_iso800`).
  - L05.2 Step 3 (Delayed Closed-Loop Control): Derives measured scene radiances (`rad_w`, `rad_d`
    in normalized linear units per ms at ISO 100) from the clean 40 ms ISO 100 capture and drives
    `simulate_ae_loop` under `delay = 2` frames (with initial product `init_product = 3200.0`,
    whereas `ae_control.py` `experiment()` uses `4000.0`) comparing `beta = 0.5` (actual base),
    `beta = 1.0` (actual base), and `beta = 0.5` with `request_base_bug = True` (Worked Ex. 5-9).
  - L05.2 Step 4 & L05.3 (Backlight Constraint Failure): Evaluates backlit dark-subject control
    (target = 0.30, measured `white/dark` ratio ~5.07x) unconstrained vs. `highlight_cap = True`
    (Worked Ex. 5-7), reporting Table 5-2 metrics (`first_entry_frame`, `confirm_frame`,
    `tail5_mean_abs_rel_err`, `max_pos_rel_overshoot`, `highlight_clip_fraction`).

Works with either:
  - Route A: live captures produced by `python3 english/companion/chapter_05/capture_ch05.py --serial <SERIAL>`
  - Route B: the extracted Google Drive archive `ch05_a17_dataset.tar.gz` (or the lightweight
             `ae-sweep.csv` committed in `english/data/captures/ch05_a17/`)

Usage:
    python3 english/companion/chapter_05/run_lab_l05.py --data-dir english/data/captures/ch05_a17
    python3 english/companion/chapter_05/run_lab_l05.py --data-dir english/data/captures/ch05_a17 --demos
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ENG_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ENG_DIR))
from companion.chapter_03.isp import encode_srgb
from companion.chapter_05.ae_control import allocate_time_priority, propose_exposure, simulate_ae_loop


def run_demos() -> None:
    """Reproduce core Chapter 5 Worked Examples (WE 5-1, 5-3, 5-6, 5-8, 5-10)."""
    import numpy as np

    print("\n=== Chapter 05 Worked Example Demos (--demos) ===")

    # Demo A — WE 5-1: Linear doubling vs. sRGB display encoding
    y_lin = np.array([0.10, 0.20], dtype=np.float64)
    y_srgb = encode_srgb(y_lin)
    enc_ratio = float(y_srgb[1] / y_srgb[0])
    assert abs(y_srgb[0] - 0.34919) < 1e-4 and abs(y_srgb[1] - 0.48453) < 1e-4
    print(f"  [WE 5-1] Linear 0.10->0.20 (2.000x) | sRGB {y_srgb[0]:.4f}->{y_srgb[1]:.4f} (ratio {enc_ratio:.3f}x != 2.000x)")

    # Demo B — WE 5-3: Highlight clipping distorts exposure ratio
    s0 = np.array([0.2, 0.8])
    s1_clipped = np.minimum(1.0, 2.0 * s0)
    clip_ratio = float(s1_clipped.mean() / s0.mean())
    assert abs(s0.mean() - 0.5) < 1e-12 and abs(s1_clipped.mean() - 0.7) < 1e-12
    assert abs(clip_ratio - 1.4) < 1e-12
    print(f"  [WE 5-3] [0.2, 0.8] mean={s0.mean():.1f} -> x2 clipped [0.4, 1.0] mean={s1_clipped.mean():.1f} (ratio {clip_ratio:.1f}x < 2.0x)")

    # Demo C — WE 5-6: Time-priority feasible vs. infeasible gain cap
    t1, g1, f1 = allocate_time_priority(8.0, t_bounds=(1.0, 6.0), g_bounds=(1.0, 4.0))
    t2, g2, f2 = allocate_time_priority(8.0, t_bounds=(1.0, 6.0), g_bounds=(1.0, 1.2))
    err_pct = (t2 * g2 - 8.0) / 8.0 * 100.0
    assert abs(t1 - 6.0) < 1e-9 and abs(g1 - 4.0 / 3.0) < 1e-9 and f1 == "ok"
    assert abs(t2 - 6.0) < 1e-9 and abs(g2 - 1.2) < 1e-9 and f2 == "infeasible_hi"
    assert abs(err_pct + 10.0) < 1e-9
    print(f"  [WE 5-6] E=8, t<=6: g<=4 -> ({t1:.1f} ms, g={g1:.3f}, {f1}) | g<=1.2 -> ({t2:.1f} ms, g={g2:.1f}, {f2}, err={err_pct:.1f}%)")

    # Demo D — WE 5-8: Log-domain geometric midpoint (beta=0.5)
    e_next, st = propose_exposure(4.0, measured=0.25, target=1.0, beta=0.5, e_bounds=(1.0, 100.0))
    assert abs(e_next - 8.0) < 1e-9 and st == "update"
    print(f"  [WE 5-8] 4 ms -> target 16 ms, beta=0.5 log step = {e_next:.1f} ms (linear mean would be 10.0 ms)")

    # Demo E — WE 5-10: First entry vs. sustained confirmation (k=3, tol=+/-5%)
    seq = [0.20, 0.32, 0.42, 0.39, 0.41, 0.40, 0.40]
    target, tol, k = 0.40, 0.05, 3
    first_entry = None
    confirm_frame = None
    streak = 0
    for idx, val in enumerate(seq, start=1):
        rel = (val - target) / target
        if abs(rel) <= tol + 1e-12:
            if first_entry is None:
                first_entry = idx
            streak += 1
            if streak >= k and confirm_frame is None:
                confirm_frame = idx
        else:
            streak = 0
    overshoot_pct = max(0.0, max((v - target) / target for v in seq)) * 100.0
    tail3_mean = float(np.mean(seq[-3:]))
    tail3_err_pct = (tail3_mean - target) / target * 100.0
    assert first_entry == 3 and confirm_frame == 5
    assert abs(overshoot_pct - 5.0) < 1e-9 and abs(tail3_mean - 0.4033333333) < 1e-6
    print(f"  [WE 5-10] first=F{first_entry}, confirm=F{confirm_frame}, max +overshoot={overshoot_pct:.1f}%, tail-3 mean={tail3_mean:.6f} ({tail3_err_pct:+.2f}%)")
    print("  [PASS] All Chapter 05 Worked Example demos verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ENG_DIR / "data" / "captures" / "ch05_a17",
        help="Directory containing ae-sweep.csv",
    )
    parser.add_argument(
        "--demos",
        action="store_true",
        help="Run reproducible Chapter 5 Worked Example demos (WE 5-1, 5-3, 5-6, 5-8, 5-10)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    sweep_csv = data_dir / "ae-sweep.csv"
    if not sweep_csv.is_file():
        raise FileNotFoundError(f"Missing {sweep_csv}. Run capture_ch05.py + analyze_ch05.py or extract Drive archive.")

    rows = list(csv.DictReader(sweep_csv.open()))
    # Note: `ae-sweep.csv` has multiple rows for repeated labels (e.g., 5A_ae_locked, 5D_flicker_*);
    # dict comprehension keeps the last row per label, while 5A_ae_locked is indexed explicitly below.
    by_lbl = {r["label"]: r for r in rows}

    print("=== Lab L05 Real-Device AE Metering, Allocation & Delayed Control (Android 17 phone) ===")

    # 1. AE Lock & Frame Duration separation (Worked Example 5-13).
    #    Columns: exp (SENSOR_EXPOSURE_TIME ms), fd (SENSOR_FRAME_DURATION ms, >= 33.33 ms floor),
    #    ISO (SENSOR_SENSITIVITY), AE_STATE (1=SEARCHING, 3=LOCKED), LOCK (0/1), raw (full-frame Gb mean).
    r_auto = by_lbl["5A_auto_ae_baseline"]
    r_lock = [r for r in rows if r["label"] == "5A_ae_locked"][0]
    print("\n[1. Camera2 AE Lock & Frame Duration Verification]")
    print(f"  Auto baseline : exp={r_auto['exposure_ms']} ms, fd={r_auto['frame_duration_ms']} ms, ISO={r_auto['iso']}, AE_STATE={r_auto['ae_state']}, LOCK={r_auto['ae_lock']}, raw={r_auto['full_raw']}")
    print(f"  AE locked     : exp={r_lock['exposure_ms']} ms, fd={r_lock['frame_duration_ms']} ms, ISO={r_lock['iso']}, AE_STATE={r_lock['ae_state']}, LOCK={r_lock['ae_lock']}, raw={r_lock['full_raw']}")

    # 2. Linear RAW vs JPEG metering ratio (20 ms -> 40 ms @ ISO 100) & Backlight clipping (150 ms vs 250 ms).
    #    Unclipped linear RAW ROIs scale ~2.00x when exposure doubles; full-frame RAW scales only 1.566x
    #    because highlight saturation grows from 4.44% to 17.96% of pixels; JPEG scales 1.167x due to tone curve.
    r20, r40 = by_lbl["5B_iso100_020ms"], by_lbl["5B_iso100_040ms"]
    r150, r250 = by_lbl["5B_iso100_150ms"], by_lbl["5B_iso100_250ms"]
    raw_ratio = float(r40["full_raw"]) / float(r20["full_raw"])
    dark_ratio = float(r40["dark_raw"]) / float(r20["dark_raw"])
    white_ratio = float(r40["white_raw"]) / float(r20["white_raw"])
    jpg_ratio = float(r40["full_jpeg"]) / float(r20["full_jpeg"])
    print("\n[2. Metering Domain Linearity (20 ms -> 40 ms @ ISO 100) & Backlight Clipping]")
    print(f"  2x exposure ratio, unclipped regions: Linear RAW dark = {dark_ratio:.3f}x, white = {white_ratio:.3f}x")
    print(f"  2x exposure ratio, full frame       : Linear RAW = {raw_ratio:.3f}x (clipped highlights do not grow)  vs.  HW-ISP JPEG = {jpg_ratio:.3f}x")
    print(f"  150 ms: dark={r150['dark_raw']} (near 0.18 target), white={r150['white_raw']} (sat={r150['white_sat_pct']}%), lamp_sat={r150['lamp_sat_pct']}%, curtain_sat={r150['curtain_sat_pct']}%")
    print(f"  250 ms: dark={r250['dark_raw']} (near 0.30),        white={r250['white_raw']} (sat={r250['white_sat_pct']}%), lamp_sat={r250['lamp_sat_pct']}%, curtain_sat={r250['curtain_sat_pct']}%")

    # 3. Equal Exposure Product Allocation (E = t_ms * ISO = 4000 ms*ISO).
    #    Printed columns: exp (ms), fd (ms), ISO, raw (full-frame Gb mean in [0,1]),
    #    jpg (full-frame luma mean), white_std (spatial horizontal-diff std / sqrt(2) in 12-bit DN
    #    on the white bedding ROI, mixing temporal sensor noise with fine fabric weave).
    print("\n[3. Time-Priority vs. Motion-Limit Allocation (E = 4000 ms*ISO)]")
    for lbl in ("5B_iso100_040ms", "5C_alloc_10ms_iso400", "5C_alloc_5ms_iso800"):
        r = by_lbl[lbl]
        print(f"  {lbl:22s}: exp={float(r['exposure_ms']):4.1f} ms | fd={float(r['frame_duration_ms']):4.1f} ms | ISO={int(r['iso']):3d} | raw={float(r['full_raw']):.4f} | jpg={float(r['full_jpeg']):.3f} | white_std={float(r['white_noise_std_dn']):.2f} DN")

    # 4. Closed-loop AE simulations driven by the measured ISO-100 radiances (signal / ms).
    #    `seq_dark` applies a 4x scene darkening step at frame 8 (0..7 bright -> 8..39 4x darker)
    #    starting from init_product=3200.0 ms*ISO.
    #    Printed Table 5-2 columns (evaluated from step frame 8 onward):
    #      first     = first frame entering +/-5% of target
    #      confirm   = first frame completing 3 consecutive frames within +/-5%
    #      tail_err  = mean |rel_error| over final 5 frames (%)
    #      overshoot = max positive relative error >= 0 (%)
    #      hi_clip   = fraction of frames (from frame 8 onward) where highlight >= 1.0 (%)
    rad_w = float(r40["white_raw"]) / 40.0
    rad_d = float(r40["dark_raw"]) / 40.0
    ratio = rad_w / rad_d
    seq_dark = [rad_w] * 8 + [rad_w / 4.0] * 32
    print("\n[4. Delayed Closed-Loop AE Dynamics (real measured radiance, delay=2, Table 5-2)]")
    for label, res in [
        ("Smoothed beta=0.5 (actual base) ", simulate_ae_loop(seq_dark, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0, init_product=3200.0)),
        ("Direct   beta=1.0 (actual base) ", simulate_ae_loop(seq_dark, target=0.18, beta=1.0, delay=2, highlight_ratio=1.0, init_product=3200.0)),
        ("Buggy    beta=0.5 (request base)", simulate_ae_loop(seq_dark, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0, init_product=3200.0, request_base_bug=True)),
        ("Backlit  dark target=0.30 (free)", simulate_ae_loop([rad_d] * 40, target=0.30, beta=0.5, delay=2, highlight_ratio=ratio, init_product=4000.0)),
        ("Backlit  dark target=0.30 (cap) ", simulate_ae_loop([rad_d] * 40, target=0.30, beta=0.5, delay=2, highlight_ratio=ratio, init_product=4000.0, highlight_cap=True)),
    ]:
        m = res["metrics"]
        print(f"  {label}: first={str(m['first_entry_frame']):4s} confirm={str(m['confirm_frame']):4s} tail_err={m['tail5_mean_abs_rel_err']*100:5.2f}% overshoot={m['max_pos_rel_overshoot']*100:5.1f}% hi_clip={m['highlight_clip_fraction']*100:5.1f}%")

    # Quick allocation sanity check under a 10 ms motion ceiling
    t_a, g_a, fl = allocate_time_priority(4000.0, t_bounds=(0.034, 10.0), g_bounds=(50.0, 1600.0))
    assert abs(t_a - 10.0) < 1e-9 and abs(g_a - 400.0) < 1e-9 and fl == "ok"
    print("\n[Allocation Check] Time-priority E=4000 under t_max=10 ms -> t=10.0 ms, ISO=400.0: PASSED")

    if args.demos:
        run_demos()


if __name__ == "__main__":
    main()
