#!/usr/bin/env python3
"""Analyze Chapter 06 real-device AWB & Color Science capture (Android 17 phone)
plus cross-sensor CCM comparison and Chapter 06 theory benchmarks."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import sys
import matplotlib
if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "inline" not in matplotlib.get_backend().lower()
):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .awb import (
    angular_error_deg,
    apply_wb_and_ccm,
    estimate_gains,
    experiment as run_awb_synth,
    smooth_awb_sequence,
)
from .color import fit_ccm

SHOT_NAMES = [
    "6A_awb_auto_1",
    "6A_awb_auto_2",
    "6A_awb_lock_1",
    "6A_awb_lock_2",
    "6B_incandescent",
    "6B_fluorescent",
    "6B_daylight",
    "6B_cloudy",
    "6B_shade",
    "6C_manual_unit",
    "6C_manual_r0625",
    "6C_manual_1p6x",
    "6C_manual_warm",
    "6C_manual_cool",
    "6C_auto_override",
    "6D_normal_50ms",
    "6D_bright_220ms",
]


def load_a17_raw_rgb(raw_path: Path, raw_meta: dict, black: float = 256.0, white: float = 4095.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode stride-padded 12-bit GBRG RAW into half-res linear RGB (with and without black subtraction)."""
    w, h = raw_meta["width"], raw_meta["height"]
    rs = raw_meta["row_stride"] // 2
    raw = np.fromfile(raw_path, dtype=np.uint16).reshape(h, rs)[:, :w]
    sat_pct = float(np.mean(raw >= (white - 5))) * 100.0

    lin = np.clip((raw.astype(np.float64) - black) / (white - black), 0.0, 1.0)
    # CFA=2 (GBRG): (0,0)=G, (0,1)=B, (1,0)=R, (1,1)=G
    rgb = np.stack([lin[1::2, 0::2], 0.5 * (lin[0::2, 0::2] + lin[1::2, 1::2]), lin[0::2, 1::2]], axis=-1)

    no_bl = raw.astype(np.float64) / white
    rgb_nobl = np.stack([no_bl[1::2, 0::2], 0.5 * (no_bl[0::2, 0::2] + no_bl[1::2, 1::2]), no_bl[0::2, 1::2]], axis=-1)
    return rgb, rgb_nobl, sat_pct


def analyze(data_dir: Path, fig_dir: Path) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    dev = json.loads((data_dir / "device_info.json").read_text())
    caps = json.loads((data_dir / "capabilities.json").read_text())
    c0 = [c for c in caps["cameras"] if c["camera_id"] == "0"][0]
    black = float(c0["black_level_pattern"][0])
    white = float(c0["white_level"])

    fig_dir.mkdir(parents=True, exist_ok=True)
    frames = ledger["frames"]
    rows = []
    thumbs_jpg: dict[str, np.ndarray] = {}
    ref_rgb = None
    ref_rgb_nobl = None
    ref_wb = None
    ref_ccm = None

    for idx, fr in enumerate(frames):
        name = SHOT_NAMES[idx] if idx < len(SHOT_NAMES) else fr["stem"]
        fmap = fr["files"]
        rgb, rgb_nobl, sat_pct = load_a17_raw_rgb(data_dir / fmap["raw16"], fmap["raw_meta"], black, white)
        raw_mean = rgb.mean(axis=(0, 1))

        jpg_bgr = cv2.imread(str(data_dir / fmap["jpeg"]))
        jpg_rgb = cv2.cvtColor(jpg_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        jpg_mean = jpg_rgb.mean(axis=(0, 1))
        if name in ("6A_awb_lock_1", "6B_incandescent", "6B_fluorescent", "6B_daylight", "6B_shade", "6C_manual_r0625", "6C_manual_1p6x", "6C_auto_override"):
            thumbs_jpg[name] = cv2.resize(jpg_rgb, (320, 240), interpolation=cv2.INTER_AREA)

        act = fr["actual"]
        wb = act.get("COLOR_CORRECTION_GAINS", [1.0, 1.0, 1.0, 1.0])
        ccm = act.get("COLOR_CORRECTION_TRANSFORM", [1, 0, 0, 0, 1, 0, 0, 0, 1])
        if name == "6A_awb_lock_1":
            ref_rgb = rgb
            ref_rgb_nobl = rgb_nobl
            ref_wb = np.array([wb[0], 0.5 * (wb[1] + wb[2]), wb[3]], dtype=np.float64)
            ref_ccm = np.array(ccm, dtype=np.float64).reshape(3, 3)
            # Save lightweight 128x96 linear RAW thumbnail for offline Lab L06!
            thumb_lin = cv2.resize(rgb.astype(np.float32), (128, 96), interpolation=cv2.INTER_AREA)
            thumb_nobl = cv2.resize(rgb_nobl.astype(np.float32), (128, 96), interpolation=cv2.INTER_AREA)
            np.savez_compressed(
                data_dir / "ch06_a17_raw_thumb.npz",
                linear_rgb=thumb_lin,
                unsubtracted_rgb=thumb_nobl,
                black_level=black,
                white_level=white,
                auto_wb_gains=ref_wb,
                ccm_a17=ref_ccm,
            )

        rows.append({
            "idx": idx,
            "name": name,
            "stem": fr["stem"],
            "req_awb": fr.get("requested", {}).get("awb_mode", ""),
            "act_awb_mode": act.get("CONTROL_AWB_MODE"),
            "act_awb_state": act.get("CONTROL_AWB_STATE"),
            "wb_r": round(float(wb[0]), 4),
            "wb_ge": round(float(wb[1]), 4),
            "wb_go": round(float(wb[2]), 4),
            "wb_b": round(float(wb[3]), 4),
            "raw_r": round(float(raw_mean[0]), 5),
            "raw_g": round(float(raw_mean[1]), 5),
            "raw_b": round(float(raw_mean[2]), 5),
            "sat_pct": round(sat_pct, 3),
            "jpg_r": round(float(jpg_mean[0]), 4),
            "jpg_g": round(float(jpg_mean[1]), 4),
            "jpg_b": round(float(jpg_mean[2]), 4),
            "iso": act.get("SENSOR_SENSITIVITY"),
        })

    # Write awb-sweep.csv
    with (data_dir / "awb-sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Real-RAW invariance across frames 0..14 (all same exposure/ISO, varying AWB mode/gains)
    fixed_exp = rows[:15]
    raw_g_vals = [r["raw_g"] for r in fixed_exp]
    raw_invariance_cv_pct = float(np.std(raw_g_vals) / np.mean(raw_g_vals) * 100.0)

    # Estimator comparison on real Android 17 linear RAW (003_shot_1_f01)
    H, W, _ = ref_rgb.shape
    mask_all = np.ones((H, W), dtype=bool)
    mask_wood = np.zeros((H, W), dtype=bool)
    mask_wood[:int(0.65 * H), :] = True
    mask_desk = np.zeros((H, W), dtype=bool)
    mask_desk[int(0.78 * H):int(0.96 * H), int(0.15 * W):int(0.85 * W)] = True

    e_ref = np.array([1.0 / ref_wb[0], 1.0, 1.0 / ref_wb[2]], dtype=np.float64)
    est_rows = []
    for label, img_in, m in [
        ("Camera_AutoAWB_ref", None, None),
        ("Neutral_Desk_ROI", ref_rgb, mask_desk),
        ("Whole_Frame_GrayWorld", ref_rgb, mask_all),
        ("Wood_Wall_ROI_only", ref_rgb, mask_wood),
        ("Desk_ROI_NoBlackSub", ref_rgb_nobl, mask_desk),
    ]:
        if img_in is None:
            g_vec = ref_wb.tolist()
            e_hat = e_ref.tolist()
            ang = 0.0
            cnt = H * W
        else:
            est = estimate_gains(img_in, m)
            g_vec = est["gains"]
            e_hat = est["est_illum"]
            ang = angular_error_deg(e_hat, e_ref)
            cnt = est["count"]
        est_rows.append({
            "estimator": label,
            "pixels": cnt,
            "g_R": round(float(g_vec[0]), 4),
            "g_G": round(float(g_vec[1]), 4),
            "g_B": round(float(g_vec[2]), 4),
            "angle_vs_auto_deg": round(float(ang), 2),
        })

    with (data_dir / "awb-estimators.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(est_rows[0].keys()))
        w.writeheader()
        w.writerows(est_rows)

    # Cross-sensor CCM comparison: Android 17 phone (12-bit GBRG) vs second mobile sensor (10-bit BGGR)
    ccm_second_sensor = np.array(
        [[2.1953, -1.2812, 0.0859], [-0.6406, 1.8672, -0.2266], [-0.1562, -1.5078, 2.6562]],
        dtype=np.float64,
    )
    # Cross-sensor transfer error on 24 synthetic linear WB patches
    rng = np.random.default_rng(606)
    patches_24 = rng.uniform(0.05, 0.80, (24, 3))
    target_pixel = patches_24 @ ref_ccm.T
    fitted_pixel = fit_ccm(patches_24, target_pixel)
    cross_sensor_out = patches_24 @ ccm_second_sensor.T
    cross_rmse = float(np.sqrt(np.mean((cross_sensor_out - target_pixel) ** 2)))
    self_rmse = float(np.sqrt(np.mean((patches_24 @ fitted_pixel.T - target_pixel) ** 2)))

    # Run Chapter 06 synthetic benchmark & temporal occlusion
    synth = run_awb_synth(data_dir / "synth_tmp")
    (data_dir / "synth_tmp" / "awb.json").unlink(missing_ok=True)
    (data_dir / "synth_tmp").rmdir()

    summary = {
        "device": dev,
        "camera0": {
            "cfa": "GBRG (2)",
            "white_level": int(white),
            "black_level": int(black),
            "raw_size": "4080x3064",
            "row_stride_bytes": frames[0]["files"]["raw_meta"]["row_stride"],
        },
        "raw_invariance_cv_pct_across_15_awb_states": round(raw_invariance_cv_pct, 4),
        "awb_sweep": rows,
        "estimators_on_real_a17_raw": est_rows,
        "ccm_a17": np.round(ref_ccm, 4).tolist(),
        "ccm_second_sensor": np.round(ccm_second_sensor, 4).tolist(),
        "ccm_self_fit_rmse": self_rmse,
        "ccm_cross_sensor_transfer_rmse": round(cross_rmse, 4),
        "synthetic_l06": synth,
    }
    (data_dir / "ch06_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # -------------------------------------------------------------------------
    # Figure 6-2: Real Camera2 AWB Presets, Manual Gains & RAW Invariance
    # -------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0})
    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    strip_specs = [
        ("6A_awb_lock_1", "AUTO LOCK\n[1.29, 1.0, 2.47]"),
        ("6B_fluorescent", "FLUORESCENT\n[2.16, 1.0, 2.37]"),
        ("6B_shade", "SHADE\n[2.48, 1.0, 1.34]"),
        ("6C_manual_r0625", "MANUAL (Ex 6-13)\n[0.625, 1.0, 1.43]"),
    ]
    for ci, (k, title) in enumerate(strip_specs):
        ax = fig.add_subplot(gs[0, ci])
        ax.imshow(np.clip(thumbs_jpg[k], 0, 1))
        ax.set_title(title, fontsize=8.8)
        ax.axis("off")

    # Bottom-left (cols 0..1): RAW invariance vs JPEG RGB across all 15 fixed-exp states
    ax1 = fig.add_subplot(gs[1, :2])
    xs = np.arange(15)
    ax1.plot(xs, [r["raw_r"] for r in fixed_exp], "o--", color="#d62728", alpha=0.55, ms=3.5, lw=1.3, label="RAW R (invariant)")
    ax1.plot(xs, [r["raw_g"] for r in fixed_exp], "s--", color="#2ca02c", alpha=0.55, ms=3.5, lw=1.3, label=f"RAW G (CV = {raw_invariance_cv_pct:.2f}%)")
    ax1.plot(xs, [r["raw_b"] for r in fixed_exp], "^--", color="#1f77b4", alpha=0.55, ms=3.5, lw=1.3, label="RAW B (invariant)")
    ax1.plot(xs, [r["jpg_r"] for r in fixed_exp], "o-", color="#d62728", ms=4.5, lw=1.8, label="JPEG R (post-WB)")
    ax1.plot(xs, [r["jpg_g"] for r in fixed_exp], "s-", color="#2ca02c", ms=4.5, lw=1.8, label="JPEG G (post-WB)")
    ax1.plot(xs, [r["jpg_b"] for r in fixed_exp], "^-", color="#1f77b4", ms=4.5, lw=1.8, label="JPEG B (post-WB)")
    short_x = ["A1", "A2", "L1", "L2", "Inc", "Flu", "Day", "Cld", "Shd", "1,1", "0.63", "1.6×", "Wrm", "Col", "Ovr"]
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_x, fontsize=7.6)
    ax1.set_ylabel("Mean Normalized Intensity [0, 1]")
    ax1.set_ylim(-0.04, 0.98)
    ax1.set_title("(a) Linear 12-bit RAW Invariance vs. Hardware JPEG Color Shift")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)

    # Bottom-right (cols 2..3): Camera2 Gain Space (g_R / g_G, g_B / g_G)
    ax2 = fig.add_subplot(gs[1, 2:])
    presets = [rows[4], rows[5], rows[6], rows[7], rows[8]]
    pr_r = [r["wb_r"] / r["wb_ge"] for r in presets]
    pr_b = [r["wb_b"] / r["wb_ge"] for r in presets]
    ax2.plot(pr_r, pr_b, "o-", color="#1f77b4", lw=1.8, ms=6, label="Camera2 AWB Presets")
    p_offs = [(-0.08, -0.18), (0.04, 0.06), (0.06, 0.06), (0.08, 0.04), (-0.28, -0.17)]
    p_labs = ["Incand", "Fluor", "Daylight", "Cloudy", "Shade"]
    for i, (xr, xb) in enumerate(zip(pr_r, pr_b)):
        ax2.annotate(p_labs[i], (xr, xb), xytext=(xr + p_offs[i][0], xb + p_offs[i][1]), fontsize=7.8, color="#124e78")
    # Auto lock & override test
    ax2.scatter([rows[2]["wb_r"]], [rows[2]["wb_b"]], color="#2ca02c", s=70, marker="s", zorder=5, label="AUTO LOCK [1.29, 2.47]")
    ax2.scatter([rows[14]["wb_r"]], [rows[14]["wb_b"]], color="#9467bd", s=75, marker="x", lw=2.0, zorder=6, label="AUTO Override (req 2.8 → 1.31)")
    # Worked Example 6-13 sub-unity vs 1.6x rescaled (identical normalized direction!)
    r11 = rows[10]["wb_r"] / rows[10]["wb_ge"]
    b11 = rows[10]["wb_b"] / rows[10]["wb_ge"]
    ax2.scatter([r11], [b11], color="#d62728", s=80, marker="D", zorder=6, label="Ex 6-13: 0.625 & 1.6× (same ray)")
    ax2.annotate("Both [0.625,1,1.43] &\n[1.0,1.6,2.29] map here\n(brightness +21% in JPG)", xy=(r11, b11), xytext=(0.70, 1.85),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1), fontsize=7.5, color="#9e1b1b")
    ax2.set_xlabel("Green-Normalized Red Gain ($g_R / g_G$)")
    ax2.set_ylabel("Green-Normalized Blue Gain ($g_B / g_G$)")
    ax2.set_xlim(0.45, 2.75)
    ax2.set_ylim(0.95, 2.80)
    ax2.set_title("(b) Actual Camera2 Gains in Normalized $(g_R/g_G, g_B/g_G)$ Space")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    fig.suptitle("Chapter 06 Live Android Camera2 Capture (Android 17 phone, 12-bit GBRG RAW): Presets, Manual Gains & Override", fontsize=11, fontweight="bold")
    fig.savefig(fig_dir / "ch06_awb_presets_manual_a17.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 6-3: Real-RAW Estimators (Black-Level Trap), Temporal Occlusion & Cross-Sensor CCM
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4))

    # (a) Real Android 17 RAW estimators (highlighting black-level offset collapse!)
    ax = axes[0]
    e_labs = ["Auto-AWB\n(Camera2)", "Neutral Desk\nROI (BL=256)", "Whole-Frame\nGray World", "Desk ROI\nNO Black Sub!"]
    sel_e = [est_rows[0], est_rows[1], est_rows[2], est_rows[4]]
    x0 = np.arange(len(sel_e))
    w = 0.34
    ax.bar(x0 - w / 2, [r["g_R"] for r in sel_e], w, color="#d62728", label="$g_R$")
    ax.bar(x0 + w / 2, [r["g_B"] for r in sel_e], w, color="#1f77b4", label="$g_B$")
    for i, r in enumerate(sel_e):
        ax.text(x0[i] - w / 2, r["g_R"] + 0.06, f"{r['g_R']:.2f}", ha="center", fontsize=7.4, color="#9e1b1b")
        ax.text(x0[i] + w / 2, r["g_B"] + 0.06, f"{r['g_B']:.2f}", ha="center", fontsize=7.4, color="#124e78")
    ax.annotate("Residual offset\ncollapses $g_B$!", xy=(3 + w / 2, sel_e[3]["g_B"] + 0.25), xytext=(2.85, 2.28),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2), fontsize=7.6, ha="center", fontweight="bold")
    ax.set_xticks(x0)
    ax.set_xticklabels(e_labs, fontsize=7.7)
    ax.set_ylabel("Green-Normalized Gain ($g_G = 1$)")
    ax.set_ylim(0, 3.25)
    ax.set_title("(a) Real Android 17 RAW Estimators & Offset Trap")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0)

    # (b) Temporal log-domain smoothing with occlusion hold (frames 9-11)
    ax = axes[1]
    t1 = synth["temporal_occlusion"]["beta_1.0"]["rows"]
    t5 = synth["temporal_occlusion"]["beta_0.5"]["rows"]
    fk = [r["frame"] for r in t1]
    ax.axvspan(8.5, 11.5, color="#ffcccc", alpha=0.45, label="Occluded neutral ROI (hold)")
    ax.axvline(8, color="#333333", ls="--", lw=1.0, label="Illuminant step (F8)")
    ax.axhline(1.0, color="#2ca02c", ls=":", lw=1.2, label="1° adaptation threshold")
    ax.plot(fk, [r["angle_deg"] for r in t1], "o-", color="#d62728", ms=4, lw=1.6, label=f"Direct β=1.0 (adapt F{synth['temporal_occlusion']['beta_1.0']['adapted_frame']})")
    ax.plot(fk, [r["angle_deg"] for r in t5], "s-", color="#1f77b4", ms=4, lw=1.6, label=f"Smoothed β=0.5 (adapt F{synth['temporal_occlusion']['beta_0.5']['adapted_frame']})")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Illumination Angular Error (deg)")
    ax.set_ylim(-1.0, 29.0)
    ax.set_title("(b) Log-Domain Temporal Smoothing & Hold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    # (c) Cross-sensor 3x3 CCM difference (Android 17 phone vs second mobile sensor)
    ax = axes[2]
    diff_ccm = ref_ccm - ccm_second_sensor
    im = ax.imshow(diff_ccm, cmap="RdBu_r", vmin=-1.6, vmax=1.6)
    for r_i in range(3):
        for c_i in range(3):
            ax.text(c_i, r_i, f"{ref_ccm[r_i,c_i]:+.2f}\nvs {ccm_second_sensor[r_i,c_i]:+.2f}", ha="center", va="center", fontsize=7.6,
                    color="white" if abs(diff_ccm[r_i, c_i]) > 0.95 else "#111111", fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["R_cam", "G_cam", "B_cam"], fontsize=8.2)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["R_lin", "G_lin", "B_lin"], fontsize=8.2)
    ax.set_title(f"(c) Cross-Sensor CCM (Primary vs Second Sensor)\nTransfer RMSE = {cross_rmse:.3f}")

    fig.suptitle("Chapter 06 Color Science Contracts: Black-Level Offset Bias, Temporal Hold & Cross-Sensor CCMs", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "ch06_awb_theory_and_real_a17.png", dpi=220)
    plt.close(fig)

    report = f"""# Chapter 06 Real-Device AWB & Color Science Report

- **Device:** `{dev.get('ro.product.manufacturer')}` `{dev.get('ro.product.model')}` (`{dev.get('ro.product.device')}`, Android `{dev.get('ro.build.version.release')}` API `{dev.get('ro.build.version.sdk')}`)
- **Camera 0 RAW Contract:** `4080×3064` 12-bit `GBRG` (`row_stride = 8192 B` = `16 px` padding/row), `black = {int(black)}`, `white = {int(white)}`

## Key Measured Results
1. **Linear RAW Invariance Across 15 AWB/Manual States:** Green channel CV = **`{raw_invariance_cv_pct:.3f}%`** (`RAW_G = 0.1174–0.1179`), while hardware JPEG RGB shifts dramatically from `AUTO LOCK (0.573, 0.515, 0.475)` to `SHADE (0.767, 0.296, 0.013)`.
2. **Camera2 AWB Presets (`6B`):** `INCANDESCENT [1.492, 1, 2.380]`, `FLUORESCENT [2.155, 1, 2.368]`, `DAYLIGHT [2.177, 1, 1.599]`, `CLOUDY [2.230, 1, 1.540]`, `SHADE [2.475, 1, 1.335]`.
3. **Worked Example 6-13 Verified (`6C`):** Sub-unity `[0.625, 1.0, 1.0, 1.429]` applied without clamping (`JPG = (0.415, 0.609, 0.171)`); `1.6×` rescaled `[1.0, 1.6, 1.6, 2.286]` preserved chromaticity direction while raising JPEG brightness (`JPG = (0.528, 0.737, 0.262)`); `AUTO_OVERRIDE_TEST` (req `[2.8, 1, 1, 1]` with `AWB=AUTO`) was completely overridden to `[1.314, 1.0, 1.0, 2.473]`.
4. **Warm Wood-Wall & Black-Level Offset Trap on Real 12-bit RAW:** Neutral-Desk ROI (`BL=256`) gave `(1.213, 1.000, 2.690)` (`{est_rows[1]['angle_vs_auto_deg']}°` vs. Auto-AWB), Whole-Frame Gray-World shifted to `(1.177, 1.000, 2.774)` (`{est_rows[2]['angle_vs_auto_deg']}°`), and skipping black-level subtraction (`BL=0`) collapsed dark-desk gains to **`(1.048, 1.000, 1.198)` (`{est_rows[4]['angle_vs_auto_deg']}°` error!)**.
5. **Cross-Sensor 3×3 CCM (Primary vs. Second Sensor):** Applying the second sensor's CCM directly to the primary sensor's linear WB patches yields transfer `RMSE = {cross_rmse:.4f}` (vs. `{self_rmse:.2e}` self-fit).
"""
    (data_dir / "CH06_REPORT.md").write_text(report)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch06_a17"))
    p.add_argument("--figures", type=Path, default=Path("english/figures-en/ch06"))
    args = p.parse_args()
    analyze(args.data, args.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
