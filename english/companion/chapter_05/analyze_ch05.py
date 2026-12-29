#!/usr/bin/env python3
"""Analyze Chapter 05 real-device AE captures from the Android 17 phone and generate figures, CSVs, and CH05_REPORT.md."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "inline" not in matplotlib.get_backend().lower()
):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ENG_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ENG_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from companion.chapter_05.ae_control import simulate_ae_loop
from capture_common import write_sha256_manifest

# Android 17 phone main camera: 12-bit GBRG RAW, 4080 x 3064.
BLACK = 256.0
WHITE = 4095.0
SAT_DN = 4095

# Regions of interest on the half-resolution green plane (y0, y1, x0, x1).
ROI_LAMP = (455, 625, 345, 445)     # lit table lamp shade (mains-powered)
ROI_WHITE = (930, 1060, 1250, 1650)  # white bedding lit by room light
ROI_DARK = (740, 1000, 400, 600)     # dark chair back in the foreground
ROI_CURTAIN = (300, 700, 700, 1150)  # sunlit curtain (the backlight)
W_SPAN = WHITE - BLACK


def load_raw_gb(data_dir: Path, frame_rec: dict) -> tuple[np.ndarray, np.ndarray]:
    meta = frame_rec["files"]["raw_meta"]
    w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
    raw = np.fromfile(data_dir / frame_rec["files"]["raw16"], dtype=np.uint8)[: h * stride].reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)
    gb_dn = raw[0::2, 0::2]  # GBRG: the green sample on the blue row
    return (gb_dn.astype(np.float64) - BLACK) / W_SPAN, gb_dn


def load_jpeg_luma(data_dir: Path, frame_rec: dict) -> np.ndarray:
    im = np.asarray(Image.open(data_dir / frame_rec["files"]["jpeg"]), dtype=np.float64) / 255.0
    return 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]


def analyze(data_dir: Path, fig_out_dir: Path | None = None) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    frames = ledger["frames"]

    rows = []
    for f in frames:
        a = f["actual"]
        gb, gb_dn = load_raw_gb(data_dir, f)
        jl = load_jpeg_luma(data_dir, f)
        cut = lambda arr, r: arr[r[0]:r[1], r[2]:r[3]]
        lamp_roi, lamp_dn = cut(gb, ROI_LAMP), cut(gb_dn, ROI_LAMP)
        wht_roi, wht_dn = cut(gb, ROI_WHITE), cut(gb_dn, ROI_WHITE)
        drk_roi = cut(gb, ROI_DARK)
        cur_roi, cur_dn = cut(gb, ROI_CURTAIN), cut(gb_dn, ROI_CURTAIN)

        rows.append(
            {
                "index": f["index"],
                "label": f["label"],
                "exposure_ms": round((a.get("SENSOR_EXPOSURE_TIME_ns") or 0) / 1e6, 3),
                "frame_duration_ms": round((a.get("SENSOR_FRAME_DURATION_ns") or 0) / 1e6, 2),
                "iso": int(a.get("SENSOR_SENSITIVITY") or 0),
                "ae_mode": int(a.get("CONTROL_AE_MODE") or 0),
                "ae_state": int(a.get("CONTROL_AE_STATE") or 0),
                "ae_lock": int(bool(a.get("CONTROL_AE_LOCK"))),
                "full_raw": round(float(gb.mean()), 5),
                "full_jpeg": round(float(jl.mean()), 4),
                "dark_raw": round(float(drk_roi.mean()), 5),
                "white_raw": round(float(wht_roi.mean()), 5),
                "white_sat_pct": round(float((wht_dn >= SAT_DN).mean() * 100.0), 2),
                # Noise from horizontal neighbor differences: the fabric folds vary slowly and cancel.
                "white_noise_std_dn": round(float(np.diff(wht_dn.astype(np.float64), axis=1).std() / np.sqrt(2.0)), 3),
                "lamp_raw": round(float(lamp_roi.mean()), 5),
                "lamp_sat_pct": round(float((lamp_dn >= SAT_DN).mean() * 100.0), 2),
                "curtain_raw": round(float(cur_roi.mean()), 5),
                "curtain_sat_pct": round(float((cur_dn >= SAT_DN).mean() * 100.0), 2),
                "full_sat_pct": round(float((gb_dn >= SAT_DN).mean() * 100.0), 2),
            }
        )

    with (data_dir / "ae-sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sweep_5b = [r for r in rows if r["label"].startswith("5B_")]
    alloc_5c = [r for r in rows if r["label"] in ("5B_iso100_040ms", "5C_alloc_10ms_iso400", "5C_alloc_5ms_iso800")]
    lock_5a = [r for r in rows if r["label"].startswith("5A_")]
    step_5e = [r for r in rows if r["label"].startswith("5E_")]

    # Real-radiance closed-loop AE dynamics driven by the measured radiances
    r40 = next(r for r in sweep_5b if r["label"] == "5B_iso100_040ms")
    rad_white = r40["white_raw"] / 40.0  # linear signal per (ms * ISO/100)
    rad_dark = r40["dark_raw"] / 40.0
    wl_ratio = rad_white / rad_dark

    # 40-frame 4x dark illumination step (frame 0..7 -> 4x darker at frame 8..39)
    seq_step = [rad_white] * 8 + [rad_white / 4.0] * 32
    sim_smooth = simulate_ae_loop(seq_step, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0, init_product=3200.0)
    sim_direct = simulate_ae_loop(seq_step, target=0.18, beta=1.0, delay=2, highlight_ratio=1.0, init_product=3200.0)
    sim_bug = simulate_ae_loop(seq_step, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0, init_product=3200.0, request_base_bug=True)
    sim_backlit_018 = simulate_ae_loop([rad_dark] * 40, target=0.18, beta=0.5, delay=2, highlight_ratio=wl_ratio, init_product=4000.0)
    sim_backlit_030 = simulate_ae_loop([rad_dark] * 40, target=0.30, beta=0.5, delay=2, highlight_ratio=wl_ratio, init_product=4000.0)

    # Figure 5-9: Real Linear RAW vs. JPEG Metering & Frame Duration / Allocation
    plt.rcParams.update({"font.size": 9.1, "axes.edgecolor": "#334E68", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=200)

    exps = np.array([r["exposure_ms"] for r in sweep_5b])
    ax1.plot(exps, [r["white_raw"] for r in sweep_5b], "o-", color="#D97706", lw=2.1, ms=5.5, label=f"White bedding ROI — Linear RAW ({sweep_5b[-1]['white_sat_pct']:.0f}% sat at 250 ms)")
    ax1.plot(exps, [r["lamp_raw"] for r in sweep_5b], "^--", color="#C53030", lw=1.7, ms=5.2, label="Table lamp ROI — Linear RAW (clips first)")
    ax1.plot(exps, [r["dark_raw"] for r in sweep_5b], "s-", color="#1B6CA8", lw=2.1, ms=5.5, label=f"Dark subject ROI — Linear RAW ({wl_ratio:.2f}× dimmer)")
    ax1.plot(exps, [r["curtain_raw"] for r in sweep_5b], "v-.", color="#B7791F", lw=1.5, ms=4.8, label="Sunlit curtain ROI — Linear RAW (backlight)")
    ax1.plot(exps, [r["full_raw"] for r in sweep_5b], "d:", color="#2B7A78", lw=1.6, ms=4.5, label="Full-frame mean — Linear RAW")
    ax1.plot(exps, [r["full_jpeg"] for r in sweep_5b], "x-", color="#6B46C1", lw=1.8, ms=6.0, label="Full-frame mean — HW-ISP JPEG (non-linear!)")
    ax1.axhline(0.18, color="#475569", ls=":", lw=1.1)
    ax1.text(255, 0.19, "0.18 target", fontsize=7.6, color="#475569", ha="right")
    ax1.set_xscale("log")
    ax1.set_xlabel("Manual SENSOR_EXPOSURE_TIME (ms, ISO 100, log scale)")
    ax1.set_ylabel("Normalized brightness (0–1)")
    ax1.set_title("A. Real Metering Domains & Backlight Clipping (Android 17 phone)")
    ax1.set_xlim(0.85, 300)
    ax1.set_ylim(-0.03, 1.08)
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.93)

    # Panel B: Frame Duration Floor (33.3 ms) + Equal-Product Allocation
    fds = np.array([r["frame_duration_ms"] for r in sweep_5b])
    ax2.plot(exps, fds, "o-", color="#183B56", lw=2.2, ms=6.0, label="Returned SENSOR_FRAME_DURATION (ms)")
    ax2.plot(exps, exps, "--", color="#94A3B8", lw=1.3, label="Ideal 1:1 line (frame duration = exposure)")
    ax2.axhline(33.33, color="#2B7A78", ls=":", lw=1.4, label="30 fps floor (33.3 ms) for exp ≤ 33 ms")
    # Annotate equal-product allocation points (40ms/100 vs 10ms/400 vs 5ms/800)
    inset_txt = (
        "Equal exposure product (4000 ms·ISO):\n"
        f"• 40 ms / ISO 100 → raw={alloc_5c[0]['full_raw']:.4f}, fd={alloc_5c[0]['frame_duration_ms']:.1f} ms (25 fps)\n"
        f"• 10 ms / ISO 400 → raw={alloc_5c[1]['full_raw']:.4f}, fd={alloc_5c[1]['frame_duration_ms']:.1f} ms (30 fps)\n"
        f"•  5 ms / ISO 800 → raw={alloc_5c[2]['full_raw']:.4f}, fd={alloc_5c[2]['frame_duration_ms']:.1f} ms (30 fps)"
    )
    ax2.text(0.32, 0.08, inset_txt, transform=ax2.transAxes, fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax2.set_xlabel("Manual SENSOR_EXPOSURE_TIME (ms)")
    ax2.set_ylabel("Returned SENSOR_FRAME_DURATION (ms)")
    ax2.set_title("B. Exposure vs. Frame Duration & Time-Priority Allocation")
    ax2.set_xlim(-5, 265)
    ax2.set_ylim(0, 270)
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.93)

    fig.tight_layout(pad=1.3)
    f54_path = data_dir / "ch05_ae_metering_a17.png"
    fig.savefig(f54_path, dpi=200, facecolor="white")
    plt.close(fig)

    # Figure 5-10: Closed-Loop Delayed AE Dynamics + Real Exposure Strip
    fig2 = plt.figure(figsize=(11.4, 5.4), dpi=200)
    gs = fig2.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.14)

    ax_loop = fig2.add_subplot(gs[0, 0:4])
    fr = np.arange(40)
    ax_loop.plot(fr, [r["subject_meas"] for r in sim_smooth["trace"]], "o-", color="#1B6CA8", lw=2.0, ms=4.0,
                 label=f"Smoothed β=0.5, actual baseline (confirm F{sim_smooth['metrics']['confirm_frame']}, tail err={sim_smooth['metrics']['tail5_mean_abs_rel_err']*100:.2f}%)")
    ax_loop.plot(fr, [r["subject_meas"] for r in sim_direct["trace"]], "s--", color="#D97706", lw=1.7, ms=3.8,
                 label=f"Direct β=1.0, actual baseline (confirm F{sim_direct['metrics']['confirm_frame']}, 0% overshoot)")
    ax_loop.plot(fr, [r["subject_meas"] for r in sim_bug["trace"]], "^:", color="#C53030", lw=1.6, ms=3.8,
                 label=f"Buggy request-baseline β=0.5, delay=2 (rings! overshoot={sim_bug['metrics']['max_pos_rel_overshoot']*100:.0f}%)")
    ax_loop.axhspan(0.18 * 0.95, 0.18 * 1.05, color="#D4EFDF", alpha=0.55, label="±5% target tolerance band (0.18)")
    ax_loop.axvline(8, color="#64748B", ls="-.", lw=1.1)
    ax_loop.text(8.3, 0.44, "4× scene darkening\n(frame 8)", fontsize=7.6, color="#334E68")
    ax_loop.set_xlabel("Streaming frame index (delay = 2 frames, real measured scene radiance)")
    ax_loop.set_ylabel("Linear metered brightness")
    ax_loop.set_title("A. Delayed Closed-Loop AE Dynamics Driven by Measured Scene Radiance (Table 5-2)")
    ax_loop.set_xlim(0, 39)
    ax_loop.set_ylim(0.02, 0.56)
    ax_loop.grid(True, ls=":", alpha=0.5)
    ax_loop.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.93)

    # Bottom row: 4 real JPEG frames (5 ms, 20 ms, 80 ms, 250 ms @ ISO 100) showing backlight trade-off
    pick_labels = ["5B_iso100_005ms", "5B_iso100_020ms", "5B_iso100_080ms", "5B_iso100_250ms"]
    by_lbl_f = {f["label"]: f for f in frames}
    by_lbl_r = {r["label"]: r for r in rows}
    for col, lbl in enumerate(pick_labels):
        ax = fig2.add_subplot(gs[1, col])
        im = Image.open(data_dir / by_lbl_f[lbl]["files"]["jpeg"]).resize((480, 360))
        r = by_lbl_r[lbl]
        ax.imshow(im)
        ax.set_title(
            f"{r['exposure_ms']:.0f} ms (ISO 100)\nDark={r['dark_raw']:.3f} · White sat={r['white_sat_pct']:.0f}%\nLamp sat={r['lamp_sat_pct']:.1f}%",
            fontsize=7.8,
        )
        ax.set_xticks([]); ax.set_yticks([])

    fig2.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.04)
    f55_path = data_dir / "ch05_ae_control_a17.png"
    fig2.savefig(f55_path, dpi=200, facecolor="white")
    plt.close(fig2)

    if fig_out_dir is not None:
        fig_out_dir.mkdir(parents=True, exist_ok=True)
        for p in (f54_path, f55_path):
            (fig_out_dir / p.name).write_bytes(p.read_bytes())

    # 5D: mains flicker. Divide a short exposure by the 16.667 ms exposure (two full 120 Hz
    # periods, so flicker averages out) row by row. Scene content cancels in the ratio and the
    # rolling shutter turns the lamp's time modulation into a ripple along the rows.
    def _gplane(lbl_prefix: str) -> np.ndarray:
        fs = [f for f in frames if f["label"].startswith(lbl_prefix)]
        return np.mean([load_raw_gb(data_dir, f)[0] for f in fs], axis=0)

    skew_ns = float(frames[0]["actual"].get("SENSOR_ROLLING_SHUTTER_SKEW_ns") or 0.0)
    full_rows = 2 * load_raw_gb(data_dir, frames[0])[1].shape[0]
    row_time_us = skew_ns / full_rows / 1e3 if skew_ns else float("nan")
    ref = _gplane("5D_flicker_16p67ms")
    lo, hi = 0.005, 0.80
    flicker_rows = []
    for tag, t_ms in [("2p00ms", 1.987), ("4p17ms", 4.157), ("8p33ms", 8.315), ("12p50ms", 12.492)]:
        g = _gplane(f"5D_flicker_{tag}")
        scale = 16.650 / t_ms
        valid = (ref > lo) & (ref < hi) & (g * scale < hi) & (g > lo / scale)
        prof = np.array([np.median(g[i][valid[i]] * scale / ref[i][valid[i]]) if valid[i].sum() > 300 else np.nan for i in range(g.shape[0])])
        prof = prof[~np.isnan(prof)]
        prof = prof / np.median(prof)
        k = np.ones(25) / 25.0
        sm = np.convolve(prof, k, mode="valid")
        flicker_rows.append({
            "exposure_ms": t_ms,
            "row_ratio_p2p_pct": round(float((np.percentile(sm, 98) - np.percentile(sm, 2)) * 100.0), 2),
            "row_ratio_rms_pct": round(float(sm.std() * 100.0), 2),
        })
    period_rows = 8.3333e3 / row_time_us if row_time_us == row_time_us else float("nan")
    flicker = {
        "row_time_us": round(row_time_us, 3),
        "rows_per_120hz_period": round(period_rows, 0),
        "periods_per_frame": round(full_rows / period_rows, 2),
        "reference": "5D_flicker_16p67ms (two 120 Hz periods)",
        "ripple_vs_reference": flicker_rows,
    }
    flicker["note"] = (
        f"row time `{flicker['row_time_us']:.2f} µs`, so one 120 Hz period spans `{flicker['rows_per_120hz_period']:.0f}` rows "
        f"(`{flicker['periods_per_frame']:.2f}` periods per frame). Row-ratio ripple against the `16.67 ms` frame: "
        + ", ".join(f"`{r['exposure_ms']:.2f} ms` → `{r['row_ratio_p2p_pct']:.1f}%` p-p" for r in flicker_rows) + "."
    )
    by_lbl_r = {r["label"]: r for r in rows}

    summary = {
        "device": "Android 17 phone (API 37)",
        "frames_captured": len(frames),
        "ae_lock_5a": lock_5a,
        "equal_product_5c": alloc_5c,
        "step_latency_5e": step_5e,
        "step_5e_note": "Frames 027 and 028 contain foreground movement that covers the lamp and part of the dark region; use the white region and the returned metadata for the step check.",
        "flicker_5d": flicker,
        "measured_radiances_iso100": {
            "white_per_ms": round(rad_white, 6),
            "dark_per_ms": round(rad_dark, 6),
            "white_to_dark_ratio": round(wl_ratio, 2),
        },
        "closed_loop_simulations": {
            "smoothed_b0p5_delay2": sim_smooth["metrics"],
            "direct_b1p0_delay2": sim_direct["metrics"],
            "bug_request_base_delay2": sim_bug["metrics"],
            "backlit_dark_target_0p18": sim_backlit_018["metrics"],
            "backlit_dark_target_0p30": sim_backlit_030["metrics"],
        },
    }
    (data_dir / "ch05_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report_lines = [
        "# Chapter 05 Real-Device Auto Exposure & Dynamic Scene Report (Android 17 Phone)",
        "",
        f"- **Device:** `{summary['device']}` (`28` full-resolution `RAW_SENSOR` + `JPEG` frames via standard Camera2 AE controls)",
        f"- **Auto-AE & AE-Lock (`5A`):** Converged at `{lock_5a[0]['exposure_ms']:.2f} ms / ISO {lock_5a[0]['iso']}` with `SENSOR_FRAME_DURATION = {lock_5a[0]['frame_duration_ms']:.1f} ms` (`CONTROL_AE_STATE: {lock_5a[0]['ae_state']} -> {lock_5a[-1]['ae_state']}`, `CONTROL_AE_LOCK = {lock_5a[-1]['ae_lock']}`, full RAW `{lock_5a[0]['full_raw']:.4f}` -> `{lock_5a[-1]['full_raw']:.4f}`).",
        f"- **Measured Scene Radiance Ratio (`5B`):** The white bedding is `{wl_ratio:.2f}×` brighter than the dark chair back. The table lamp clips first (`{by_lbl_r['5B_iso100_005ms']['lamp_sat_pct']:.1f}%` at `5 ms`, `{by_lbl_r['5B_iso100_250ms']['lamp_sat_pct']:.1f}%` at `250 ms`); the sunlit curtain reaches `{by_lbl_r['5B_iso100_040ms']['curtain_sat_pct']:.1f}%` saturation at `40 ms`; the white bedding reaches `{by_lbl_r['5B_iso100_250ms']['white_sat_pct']:.1f}%` at `250 ms`.",
        f"- **Mains flicker (`5D`):** {flicker['note']}",
        f"- **Manual exposure step (`5E`):** request `10 -> 60 ms`; returned exposures `{', '.join(str(r['exposure_ms']) for r in step_5e)}` ms, frame durations `{', '.join(str(r['frame_duration_ms']) for r in step_5e)}` ms. White-region RAW `{', '.join(format(r['white_raw'], '.4f') for r in step_5e)}` (ratio `{step_5e[1]['white_raw'] / step_5e[0]['white_raw']:.2f}×` for a `6×` exposure step). Frames `027` and `028` contain foreground movement over the lamp and dark regions; the white region is unaffected.",
        "",
        "## 1. Equal Exposure Product Allocation (`5C`, `E = 4000 ms·ISO`)",
        "",
        "| Setting | Exposure (ms) | Frame Duration (ms) | ISO | Full RAW Mean | Full JPEG Luma | White Patch Noise σ (DN) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in alloc_5c:
        report_lines.append(
            f"| `{r['label']}` | {r['exposure_ms']:.1f} | {r['frame_duration_ms']:.1f} | {r['iso']} | {r['full_raw']:.4f} | {r['full_jpeg']:.3f} | {r['white_noise_std_dn']:.2f} |"
        )
    report_lines += [
        "",
        "## 2. Closed-Loop Delayed AE Controller on Real Measured Radiances (`delay = 2`, Table 5-2)",
        "",
        "| Controller Configuration | First Entry | Confirm Frame | Tail-5 Mean |Err| | Max +Overshoot | Highlight Clip (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in summary["closed_loop_simulations"].items():
        report_lines.append(
            f"| `{name}` | {m['first_entry_frame']} | {m['confirm_frame']} | {m['tail5_mean_abs_rel_err']*100:.2f}% | {m['max_pos_rel_overshoot']*100:.1f}% | {m['highlight_clip_fraction']*100:.1f}% |"
        )
    (data_dir / "CH05_REPORT.md").write_text("\n".join(report_lines) + "\n")
    write_sha256_manifest(data_dir)
    print("Chapter 05 analysis complete ->", data_dir)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    default_dir = ENG_DIR / "data" / "captures" / "ch05_a17"
    parser = argparse.ArgumentParser(description="Analyze a Chapter 5 capture folder (AE lock, metering sweep, allocation, flicker, closed loop).")
    parser.add_argument("--data-dir", type=Path, default=default_dir, help="Capture folder (default: the archived ch05_a17)")
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Where to write the figures (default: english/figures-en/ch05 for ch05_a17, otherwise --data-dir)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    fig_dir = args.fig_dir or (ENG_DIR / "figures-en" / "ch05" if data_dir == default_dir.resolve() else data_dir)
    analyze(data_dir, fig_dir)
