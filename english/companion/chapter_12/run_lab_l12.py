#!/usr/bin/env python3
"""Offline & real-device Lab L12 verification runner for Chapter 12.

Maps directly to Lab L12 sections (L12.1–L12.2) and Chapter 12 worked examples/equations
on the Android 17 phone dataset (12A static OFF, 12B pan OFF, 12C static OIS+EIS ON,
12D moving foreground OFF) without requiring the raw I420 binary clips (uses lightweight
CSVs, JSON summaries, and `ch12_a17_compact.npz`):
  Check 1 (L12.2 Step 1): Analytical sign convention (Ex. 12-2), centered/causal smoothing
    Equation (12-6) jitter `J` (Ex. 12-5/12-6), and 640x480 common-crop FoV (Ex. 12-10/12-11).
  Check 2 (L12.2 Step 4): Real 29.993 fps frame spacing (`33.341 ms`) & rolling-shutter
    readout span (`3.845 ms`, `8.03 us/row` over 480 rows, Ex. 12-12/12-13).
  Check 3 (L12.2 Step 4): Hardware OIS+EIS (12C) vs. OIS/EIS OFF (12A) jitter reduction
    (`J_2d` in px^2), gyro-to-image transfer attenuation (%), and callback latency delta (ms).
  Check 4 (L12.2 Step 4): 12B handheld pan ablation comparing centered lookahead (L=2),
    causal lag (a=0.10), and false freeze (s_k=0) against FoV retention and intent RMSE (Ex. 12-8).
  Check 5 (L12.2 Step 4): Synchronized 396.1 Hz gyroscope vs. optical correlation at dt=0 ms
    on REALTIME clock vs. naive `callback_arrival_elapsed_ns` error (Sections 12.5.4–12.5.5).
  Check 6 (L12.2 Step 4): 12D foreground majority pull & 70%-trimmed L1 breakdown vs.
    unaffected gyroscope motion (Ex. 12-3).
  Check 7 (L12.2 Step 3/4): Companion `video.stabilize()` on real 18-frame 40x40 12A crop
    `sub_chk_12a` and weak-texture rejection on `blank_pair_12a` via `registration.estimate()`.
  Check 8 (L12.1–L12.2 Step 3): Companion `video.experiment()` T13 synthetic baseline regression.

Usage:
  PYTHONPATH=english python3 -m companion.chapter_12.run_lab_l12 \
      --data-dir english/data/captures/ch12_a17
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

from companion.chapter_12.video import smooth_path, common_crop, stabilize, experiment as run_t13_experiment
from companion.chapter_08.registration import estimate, remap


def _J_1d(q: np.ndarray) -> float:
    """Equation (12-6) 1D second-difference acceleration jitter proxy mean(diff(q, n=2)^2) in px^2."""
    return float(np.mean(np.diff(q, n=2) ** 2))


def _J_2d(q: np.ndarray) -> float:
    """Equation (12-6) 2D second-difference acceleration jitter proxy J_x + J_y in px^2."""
    dd = np.diff(q, n=2, axis=0)
    return float(np.mean(np.sum(dd ** 2, axis=1)))


def run_lab(data_dir: Path) -> bool:
    """Run all 8 offline and real-device Lab L12 checks and print `[PASS]`/`[FAIL]` per check."""
    summary = json.loads((data_dir / "ch12_summary.json").read_text())
    compact = np.load(data_dir / "ch12_a17_compact.npz")
    ablation_rows = list(csv.DictReader((data_dir / "ch12_smoothing_ablation.csv").open()))
    clock_rows = list(csv.DictReader((data_dir / "ch12_clock_offset_sweep.csv").open()))

    checks: list[tuple[str, bool, str]] = []

    # 1. Analytical Worked Examples (12-2 sign, 12-5/12-6 smoothing, 12-10/12-11 common crop)
    imp = np.zeros((16, 24, 3), dtype=float)
    imp[8, 13, :] = 1.0  # bright point shifted +3 from col 10 -> 13 (forward compensation c = -3)
    # registration.remap(img, dx, dy) takes inverse lookup offset (-c = +3) so x_in = x_out + 3
    recovered, mask = remap(imp, +3, 0)
    sign_ok = bool(recovered[8, 10, 0] > 0.99 and mask[8, 10])

    q_toy = np.array([0.0, 3.0, 0.0, 3.0, 0.0])
    s_cent = np.array([0.0, 1.0, 2.0, 1.0, 0.0])  # book endpoint-retaining centered 3-pt rule
    s_caus = smooth_path(np.column_stack([q_toy, np.zeros_like(q_toy)]), k=0.5, lookahead=0)[:, 0]
    toy_ok = (
        abs(_J_1d(q_toy) - 36.0) < 1e-9
        and abs(_J_1d(s_cent) - 4.0 / 3.0) < 1e-9
        and abs(_J_1d(s_caus) - 4.27734375) < 1e-9
    )
    # Single-frame shift (+12, +8) -> 628x472 (96.49%); full-sequence x in [-12, 12], y in [-8, 8] -> 616x464 (93.04%)
    fov_single = (640 - 12) * (480 - 8) / (640 * 480)
    fov_inter = (640 - 24) * (480 - 16) / (640 * 480)
    fov_ok = abs(fov_single - 0.964895833) < 1e-6 and abs(fov_inter - 0.930416667) < 1e-6
    checks.append((
        "1. Analytical sign, smoothing & crop contracts (Ex. 12-2/5/6/10/11)",
        sign_ok and toy_ok and fov_ok,
        f"sign_peak={recovered[8,10,0]:.2f}, J_raw=36.0, J_cent={_J_1d(s_cent):.4f}, J_caus={_J_1d(s_caus):.6f}, FoV={fov_inter:.6f}",
    ))

    # 2. Real Android 17 frame duration & rolling-shutter readout (Worked Ex. 12-12 & 12-13)
    c12a = summary["clips"]["12A_static_off"]
    c12c = summary["clips"]["12C_static_ois_eis"]
    timing_ok = (
        c12a["frames"] == 120
        and c12a["dropped_frames"] == 0
        and abs(c12a["dt_mean_ms"] - 33.3409) < 0.05
        and c12a["dt_std_ms"] < 0.01
        and 3.0 < c12a["rolling_shutter_skew_ms"] < 5.0
    )
    checks.append((
        "2. Real Android 17 30 fps frame spacing & rolling-shutter span (Ex. 12-12/13)",
        timing_ok,
        f"fps={c12a['measured_fps']:.3f}, dt={c12a['dt_mean_ms']:.4f}±{c12a['dt_std_ms']:.5f} ms, RS={c12a['rolling_shutter_skew_ms']:.3f} ms ({c12a['row_interval_us']:.2f} µs/row)",
    ))

    # 3. Hardware OIS+EIS (12C) vs Raw OFF (12A) jitter & callback-from-exposure-start latency
    cmp_hw = summary["ois_eis_comparison"]
    hw_ok = (
        c12a["ois_mode"] == 0
        and c12a["eis_mode"] == 0
        and c12c["ois_mode"] == 1
        and c12c["eis_mode"] == 2  # PREVIEW_STABILIZATION
        and cmp_hw["raw_J_reduction_factor"] > 100.0
        and cmp_hw["transfer_gain_attenuation_pct"] > 60.0
        and cmp_hw["extra_eis_pipeline_latency_ms"] > 15.0
    )
    checks.append((
        "3. Hardware OIS+EIS (12C) vs. OIS/EIS OFF (12A) jitter & latency",
        hw_ok,
        f"J: {cmp_hw['J_2d_off_px2']:.4f}->{cmp_hw['J_2d_ois_eis_px2']:.4f} px^2 ({cmp_hw['raw_J_reduction_factor']:.1f}x), gain -{cmp_hw['transfer_gain_attenuation_pct']:.1f}%, latency +{cmp_hw['extra_eis_pipeline_latency_ms']:.2f} ms",
    ))

    # 4. Pan intent preservation vs causal lag & false freezing on 12B (Ex. 12-8)
    b_by_m = {r["method"]: r for r in ablation_rows if r["clip"] == "12B_pan_off"}
    b_l2 = b_by_m["Centered 5-pt (L=2)"]
    b_c10 = b_by_m["Causal (a=0.10)"]
    b_frz = b_by_m["Freeze (s_k=0)"]
    pan_ok = (
        float(b_l2["jitter_reduction_pct"]) > 75.0
        and float(b_l2["fov_retention_pct"]) > 98.0
        and float(b_c10["max_abs_cy"]) > 30.0
        and float(b_c10["intent_rmse_px"]) > 2.0 * float(b_l2["intent_rmse_px"])
        and float(b_frz["J_2d"]) == 0.0
        and float(b_frz["fov_retention_pct"]) < 75.0
        and float(b_frz["intent_rmse_px"]) > 80.0
    )
    checks.append((
        "4. 12B handheld pan: centered intent vs. causal lag & false freeze (Ex. 12-8)",
        pan_ok,
        f"L=2 FoV={b_l2['fov_retention_pct']}% err={b_l2['intent_rmse_px']}px | a=0.10 lag={b_c10['max_abs_cy']}px FoV={b_c10['fov_retention_pct']}% | freeze FoV={b_frz['fov_retention_pct']}% err={b_frz['intent_rmse_px']}px",
    ))

    # 5. Synchronized 396 Hz gyroscope & clock-offset audit (Sec. 12.5.4-12.5.5)
    a_zero = [float(r["corr_dy_neg_wy"]) for r in clock_rows if r["clip"] == "12A_static_off" and r["mode"] == "shifted_sensor_ts" and float(r["offset_ms"]) == 0.0][0]
    a_cb = [r for r in clock_rows if r["clip"] == "12A_static_off" and r["mode"] == "callback_arrival_ts"][0]
    b_zero = [float(r["corr_dy_neg_wy"]) for r in clock_rows if r["clip"] == "12B_pan_off" and r["mode"] == "shifted_sensor_ts" and float(r["offset_ms"]) == 0.0][0]
    sync_ok = a_zero > 0.97 and b_zero > 0.99 and float(a_cb["corr_dy_neg_wy"]) < 0.75
    checks.append((
        "5. Camera-IMU REALTIME clock alignment vs. callback arrival error",
        sync_ok,
        f"12A r(0ms)={a_zero:.4f} vs callback(+{a_cb['offset_ms']}ms) r={a_cb['corr_dy_neg_wy']} | 12B r(0ms)={b_zero:.4f}",
    ))

    # 6. 12D foreground majority pull & robust-estimator breakdown (Ex. 12-3)
    fg = summary["fg_mismatch_12d"]
    fg_ok = (
        fg["full_l1_corr_y"] < 0.0
        and fg["trim70_l1_corr_y"] < 0.0
        and abs(fg["full_l1_end_y_px"]) > 300.0
        and abs(fg["trim70_l1_end_y_px"]) > 300.0
        and fg["gyro_true_J_2d"] < 1.0
    )
    checks.append((
        "6. 12D foreground pull & 70%-trimmed breakdown vs. gyro (Ex. 12-3)",
        fg_ok,
        f"full_L1 r={fg['full_l1_corr_y']:+.3f} (end {fg['full_l1_end_y_px']:+.0f}px), trim70 r={fg['trim70_l1_corr_y']:+.3f} (end {fg['trim70_l1_end_y_px']:+.0f}px), gyro J={fg['gyro_true_J_2d']:.3f}",
    ))

    # 7. Live companion video.stabilize() & registration.estimate() on real Android 17 crops
    # `sub_chk_12a`: shape (18, 40, 40, 3) normalized [0, 1]; `blank_pair_12a`: shape (2, 120, 48, 3)
    sub_chk = compact["sub_chk_12a"]
    blank_pair = compact["blank_pair_12a"]
    _, v_c, rep_c = stabilize(sub_chk, lookahead=0)
    _, v_l, rep_l = stabilize(sub_chk, lookahead=2)
    x0, y0, x1, y1 = rep_c["crop_xyxy"]
    j_raw_c = _J_2d(np.array(rep_c["path"], float))
    j_des_c = _J_2d(np.array(rep_c["desired"], float))
    j_des_l = _J_2d(np.array(rep_l["desired"], float))
    blank_est = estimate(blank_pair[0], blank_pair[1], 4)
    crop_ok = (
        bool(v_c[:, y0:y1, x0:x1].all())
        and j_des_c < 0.1 * j_raw_c
        and j_des_l < 0.1 * j_raw_c
        and (not blank_est["success"])
        and blank_est["texture"] < 0.01
    )
    checks.append((
        "7. Companion video.stabilize() & weak-texture gate on real 12A crops",
        crop_ok,
        f"J_raw={j_raw_c:.3f}->causal={j_des_c:.3f}/L2={j_des_l:.3f}, crop={rep_c['crop_xyxy']}, blank_ok={not blank_est['success']} (tex={blank_est['texture']:.5f})",
    ))

    # 8. Companion video.experiment() T13 baseline regression (runs in temporary directory)
    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / "t13"
        run_t13_experiment(out_p)
        t13 = json.loads((out_p / "video.json").read_text())
        t13_ok = (
            t13["causal"]["desired_acceleration_rms"] < t13["causal"]["raw_acceleration_rms"]
            and t13["lookahead2"]["desired_acceleration_rms"] < t13["lookahead2"]["raw_acceleration_rms"]
            and t13["causal"]["crop_fraction"] > 0.7
            and abs(t13["lookahead2"]["declared_lookahead_ms"] - 2000.0 / 30.0) < 1e-6
        )
        checks.append((
            "8. Companion video.py T13 synthetic regression check",
            t13_ok,
            f"causal_rms={t13['causal']['desired_acceleration_rms']:.3f}, L2_rms={t13['lookahead2']['desired_acceleration_rms']:.3f}, lookahead={t13['lookahead2']['declared_lookahead_ms']:.2f}ms",
        ))

    all_ok = True
    print("\n=== Lab L12 Verification Summary (Android 17 real-device + T13 offline) ===")
    for title, ok, detail in checks:
        tag = "[PASS]" if ok else "[FAIL]"
        all_ok = all_ok and ok
        print(f"  {tag} {title}\n         {detail}")
    print(f"\nOverall Lab L12 status: {'ALL PASS' if all_ok else 'FAILED'} ({sum(1 for _, ok, _ in checks if ok)}/{len(checks)})")
    return all_ok


def run_demos() -> None:
    """Print reproducible Worked Example demos (12-2..12-12) using `video.py` and `registration.remap`."""
    print("\n=== Chapter 12 Worked Example Demos ===")

    # Demo A: WE 12-2 & 12-9 — increment sign & wrong-direction inverse remapping
    imp = np.zeros((16, 24, 3), dtype=float)
    imp[8, 13, :] = 1.0  # bright point shifted +3 from col 10 -> 13
    ok_img, ok_m = remap(imp, +3, 0)
    bad_img, _ = remap(imp, -3, 0)
    ok_x = int(np.argmax(ok_img[8, :, 0]))
    bad_x = int(np.argmax(bad_img[8, :, 0]))
    print(f"  Demo A (WE 12-2/12-9): input peak x=13 (shift +3) | inverse +3 -> x={ok_x} (valid={bool(ok_m[8, ok_x])}) | wrong -3 -> x={bad_x} (+6 drift)")

    # Demo B: WE 12-4 — cumulative drift from a single misestimated increment
    d_true = np.array([2, -1, 2])
    d_est = np.array([2, 0, 2])
    q_true = np.concatenate([[0], np.cumsum(d_true)])
    q_est = np.concatenate([[0], np.cumsum(d_est)])
    print(f"  Demo B (WE 12-4): true q={q_true.tolist()} vs est q={q_est.tolist()} (permanent {int(q_est[-1] - q_true[-1]):+d} px bias)")

    # Demo C: WE 12-5, 12-6 & 12-7 — centered 3-pt vs causal a=0.5 smoothing & lookahead
    q_toy = np.array([0.0, 3.0, 0.0, 3.0, 0.0])
    s_cent = np.array([0.0, 1.0, 2.0, 1.0, 0.0])  # endpoint-retaining 3-pt window
    s_caus = smooth_path(np.column_stack([q_toy, np.zeros_like(q_toy)]), k=0.5, lookahead=0)[:, 0]
    print(f"  Demo C (WE 12-5/12-6/12-7): raw J={_J_1d(q_toy):.2f} | cent s={s_cent.tolist()}, c={(s_cent - q_toy).tolist()}, J={_J_1d(s_cent):.4f} (33.33 ms @ 30 fps)")
    print(f"    causal a=0.5 s={np.round(s_caus, 4).tolist()}, c={np.round(s_caus - q_toy, 4).tolist()}, J={_J_1d(s_caus):.6f} (0 ms lookahead)")

    # Demo D: WE 12-8 — false success of complete freezing on an ideal pan q_k = k
    k_idx = np.arange(6, dtype=float)
    s_freeze = np.zeros_like(k_idx)
    print(f"  Demo D (WE 12-8): pan q_k=k J={_J_1d(k_idx):.1f} vs frozen s=0 J={_J_1d(s_freeze):.1f} (same score, final lag={float(s_freeze[-1] - k_idx[-1]):.1f} px)")

    # Demo E: WE 12-10, 12-11 & 12-12 — common crop FoV on 640x480 & rolling-shutter row span
    m_single = np.zeros((1, 480, 640), dtype=bool)
    m_single[0, 8:, 12:] = True  # shift (+12, +8) uncovers left & top borders
    x0, y0, x1, y1 = common_crop(m_single)
    m_seq = np.zeros((2, 480, 640), dtype=bool)
    m_seq[0, 8:, 12:] = True
    m_seq[1, :472, :628] = True
    ix0, iy0, ix1, iy1 = common_crop(m_seq)
    rs_ms = 479 * 20e-3
    print(f"  Demo E (WE 12-10/12-11/12-12): single (+12,+8) -> {x1-x0}x{y1-y0} ({(x1-x0)*(y1-y0)/(640*480):.6f}) | seq -> {ix1-ix0}x{iy1-iy0} ({(ix1-ix0)*(iy1-iy0)/(640*480):.6f})")
    print(f"    480 rows @ 20 us/row -> 479 gaps = {rs_ms:.2f} ms ({rs_ms * 1e-3:.5f} rad @ 1 rad/s)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline Lab L12 verification on the Android 17 phone dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("english/data/captures/ch12_a17"))
    parser.add_argument("--demos", action="store_true", help="Print Worked Example 12-2..12-12 demos via video.py helpers.")
    args = parser.parse_args()
    ok = run_lab(args.data_dir)
    if args.demos:
        run_demos()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
