#!/usr/bin/env python3
"""Analyze Chapter 02 real-device RAW captures from an Android 17 phone (API 37) and generate figures, CSVs, and CH02_REPORT.md."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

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
from companion.chapter_02.sensor import normalize, fit_noise
from capture_common import write_sha256_manifest

BLACK = 256.0
WHITE = 4095.0
W_SPAN = WHITE - BLACK  # 3839.0 DN
# GBRG on Camera 0: row 0 is (Gb, B), row 1 is (R, Gr)
PHASES = [("Gb", 0, 0), ("B", 0, 1), ("R", 1, 0), ("Gr", 1, 1)]

# Even-aligned 120x160 uniform ROIs spanning dark-to-white levels in 4080x3064 RAW coordinates
ROIS = {
    "white_patch": (1720, 1840, 2640, 2800),
    "paper_white": (2120, 2240, 2080, 2240),
    "light_gray": (2520, 2640, 2560, 2720),
    "mid_gray": (2760, 2880, 2880, 3040),
    "dark_gray": (2360, 2480, 3760, 3920),
    "black_patch": (520, 640, 880, 1040),
}


def load_raw(data_dir: Path, frame_rec: dict) -> np.ndarray:
    meta = frame_rec["files"]["raw_meta"]
    w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
    buf = np.fromfile(data_dir / frame_rec["files"]["raw16"], dtype=np.uint8)
    return buf[: h * stride].reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)


def detrend_plane(patch: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    A = np.column_stack([np.ones(patch.size), xx.ravel(), yy.ravel()])
    coef, *_ = np.linalg.lstsq(A, patch.ravel(), rcond=None)
    return (patch.ravel() - A @ coef).reshape(patch.shape)


def analyze(data_dir: Path, fig_out_dir: Path | None = None) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    caps = json.loads((data_dir / "capabilities.json").read_text())
    frames = ledger["frames"]
    by_lbl: dict[str, list[dict]] = {}
    for f in frames:
        by_lbl.setdefault(f["label"], []).append(f)

    # 1. Per-frame summary statistics (frame-statistics.csv)
    frame_stats_rows = []
    for f in frames:
        raw = load_raw(data_dir, f).astype(np.float64)
        a = f["actual"]
        exp_ms = (a.get("SENSOR_EXPOSURE_TIME_ns") or 0) / 1e6
        iso = int(a.get("SENSOR_SENSITIVITY") or 0)
        rs_ms = (a.get("SENSOR_ROLLING_SHUTTER_SKEW_ns") or 0) / 1e6
        norm, valid = normalize(raw, [BLACK] * 4, WHITE)
        sat_pct = float((~valid).mean() * 100.0)
        below_black_pct = float((raw < BLACK).mean() * 100.0)
        frame_stats_rows.append(
            {
                "index": f["index"],
                "stem": f["stem"],
                "label": f["label"],
                "exposure_ms": round(exp_ms, 4),
                "iso": iso,
                "rolling_shutter_ms": round(rs_ms, 3),
                "raw_mean_dn": round(float(raw.mean()), 3),
                "raw_std_dn": round(float(raw.std()), 3),
                "norm_mean": round(float(norm.mean()), 5),
                "sat_pct": round(sat_pct, 4),
                "below_black_pct": round(below_black_pct, 4),
            }
        )

    with (data_dir / "frame-statistics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(frame_stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(frame_stats_rows)

    # 2. Temporal-pair PTC measurements across all 4 GBRG phases (temporal-pairs.csv)
    # Note: Android Camera2 SENSOR_NOISE_PROFILE is always ordered in canonical [R, Gr, Gb, B]
    # regardless of CFA phase; map our GBRG phase index (0=Gb, 1=B, 2=R, 3=Gr) to canonical index.
    hal_canonical_idx = {"R": 0, "Gr": 1, "Gb": 2, "B": 3}

    pair_rows = []
    ptc_fits: dict[str, dict] = {}
    ptc_plot_data: dict[int, dict] = {}

    for iso_tag, iso_val in [("2B_iso100", 100), ("2B_iso400", 400)]:
        clean_by_phase: dict[int, list[tuple[float, float]]] = {p: [] for p in range(4)}
        all_by_phase: dict[int, list[tuple[float, float]]] = {p: [] for p in range(4)}
        gb_clean_pts, gb_clip_pts = [], []

        for lbl, flist in sorted(by_lbl.items()):
            if not lbl.startswith(iso_tag) or len(flist) < 2:
                continue
            r1 = load_raw(data_dir, flist[0]).astype(np.float64)
            r2 = load_raw(data_dir, flist[1]).astype(np.float64)
            exp_ms = flist[0]["actual"]["SENSOR_EXPOSURE_TIME_ns"] / 1e6

            for rname, (y0, y1, x0, x1) in ROIS.items():
                for p_idx, (pname, dy, dx) in enumerate(PHASES):
                    p1 = r1[y0 + dy : y1 : 2, x0 + dx : x1 : 2]
                    p2 = r2[y0 + dy : y1 : 2, x0 + dx : x1 : 2]
                    m1 = float(p1.mean() - BLACK)
                    m2 = float(p2.mean() - BLACK)
                    drift = float(m1 - m2)
                    m = 0.5 * (m1 + m2)
                    sat_frac = float(((p1 >= WHITE) | (p2 >= WHITE)).mean())
                    tvar = float(np.var(p1 - p2, ddof=1) / 2.0)
                    svar = float(np.var(detrend_plane(0.5 * (p1 + p2)), ddof=1))
                    # Allow up to 8 DN inter-frame drift on 12-bit scale (~2 DN on 10-bit equivalent)
                    is_clean = sat_frac < 0.001 and abs(drift) < 8.0
                    pair_rows.append(
                        {
                            "label": lbl,
                            "roi": rname,
                            "iso": iso_val,
                            "exposure_ms": round(exp_ms, 4),
                            "phase": p_idx,
                            "phase_name": pname,
                            "mean_black_subtracted_dn": round(m, 4),
                            "pair_mean_difference_dn": round(drift, 4),
                            "pair_noise_variance_dn2": round(tvar, 4),
                            "spatial_detrended_variance_dn2": round(svar, 4),
                            "saturated_fraction": round(sat_frac, 6),
                            "clean_for_fit": int(is_clean),
                        }
                    )
                    all_by_phase[p_idx].append((m, tvar))
                    if is_clean:
                        clean_by_phase[p_idx].append((m, tvar))
                    if p_idx == 0:  # Gb
                        (gb_clean_pts if is_clean else gb_clip_pts).append((m, tvar, sat_frac, exp_ms, rname))

        hal_np = [f["actual"]["SENSOR_NOISE_PROFILE"] for f in frames if f["actual"]["SENSOR_SENSITIVITY"] == iso_val][0]
        iso_summary = {}
        for p_idx, (pname, _, _) in enumerate(PHASES):
            ms = np.array([x[0] for x in clean_by_phase[p_idx]])
            vs = np.array([x[1] for x in clean_by_phase[p_idx]])
            fit = fit_noise(ms, vs)
            K = fit["shot_dn"]
            vr = fit["read_variance_dn2"]
            sig_r_dn = float(np.sqrt(vr))
            sig_r_e = float(sig_r_dn / K) if K > 0 else 0.0
            ms_all = np.array([x[0] for x in all_by_phase[p_idx]])
            vs_all = np.array([x[1] for x in all_by_phase[p_idx]])
            fit_all = fit_noise(ms_all, vs_all)
            c_idx = hal_canonical_idx[pname]
            iso_summary[pname] = {
                "clean_points": len(ms),
                "total_points": len(ms_all),
                "K_dn_per_e": round(K, 5),
                "read_var_dn2": round(vr, 4),
                "read_std_dn": round(sig_r_dn, 4),
                "read_std_e": round(sig_r_e, 2),
                "rmse_dn2": round(fit["residual_rmse_dn2"], 3),
                "S_norm": float(K / W_SPAN),
                "O_norm": float(vr / (W_SPAN**2)),
                "hal_S_norm": float(hal_np[c_idx][0]),
                "hal_O_norm": float(hal_np[c_idx][1]),
                "fwc_est_e": round(W_SPAN / K, 0) if K > 0 else 0.0,
                "dr_db_est": round(20.0 * np.log10((W_SPAN / K) / sig_r_e), 2) if (K > 0 and sig_r_e > 0) else 0.0,
                "biased_K_with_clipped": round(fit_all["shot_dn"], 5),
                "biased_rmse_with_clipped": round(fit_all["residual_rmse_dn2"], 2),
            }
        ptc_fits[f"iso_{iso_val}"] = iso_summary
        ptc_plot_data[iso_val] = {"clean": gb_clean_pts, "clipped": gb_clip_pts, "fit": iso_summary["Gb"]}

    with (data_dir / "temporal-pairs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    # 3. Same-brightness triad (ISO 100 @ 40 ms, ISO 400 @ 10 ms, ISO 1600 @ 2.5 ms)
    y0, y1, x0, x1 = ROIS["white_patch"]
    triad = []
    triad_crops = []
    for lbl in ["2B_iso100_40ms", "2B_iso400_10ms", "2C_iso1600_2p5ms"]:
        f1, f2 = by_lbl[lbl][:2]
        r1 = load_raw(data_dir, f1).astype(np.float64)
        r2 = load_raw(data_dir, f2).astype(np.float64)
        p1 = r1[y0:y1:2, x0:x1:2]  # Gb at (0, 0)
        p2 = r2[y0:y1:2, x0:x1:2]
        m = float(0.5 * (p1.mean() + p2.mean()) - BLACK)
        tstd = float(np.sqrt(np.var(p1 - p2, ddof=1) / 2.0))
        snr = float(m / tstd)
        snr_db = float(20.0 * np.log10(snr))
        exp_ms = f1["actual"]["SENSOR_EXPOSURE_TIME_ns"] / 1e6
        iso = int(f1["actual"]["SENSOR_SENSITIVITY"])
        triad.append(
            {
                "label": lbl,
                "exposure_ms": round(exp_ms, 2),
                "iso": iso,
                "mean_dn": round(m, 2),
                "temporal_std_dn": round(tstd, 3),
                "snr_linear": round(snr, 2),
                "snr_db": round(snr_db, 2),
            }
        )
        # Zoomed crop spanning the 2x2 checkerboard center vertex (full y=1410..1590, x=2308..2668 -> 90x180 Gb)
        edge_g = r1[1410:1590:2, 2308:2668:2] - BLACK
        triad_crops.append((lbl, exp_ms, iso, m, tstd, snr, snr_db, edge_g, p1 - BLACK))

    # 4. FPN vs. Temporal Noise Burst (N=1,2,4,8 at ISO 400 @ 10 ms)
    burst_frames = by_lbl["2B_iso400_10ms"] + by_lbl["2D_fpn_iso400_10ms"]
    stack = np.stack(
        [load_raw(data_dir, f)[y0:y1:2, x0:x1:2].astype(np.float64) - BLACK for f in burst_frames],
        axis=0,
    )
    tvar_pixel_mean = float(np.mean(np.var(stack, axis=0, ddof=1)))
    fpn_rows = []
    for N in [1, 2, 4, 8]:
        avg = stack[:N].mean(axis=0)
        svar = float(np.var(detrend_plane(avg), ddof=1))
        pred_tvar = tvar_pixel_mean / N
        fpn_est = max(0.0, svar - pred_tvar)
        fpn_rows.append(
            {
                "N": N,
                "spatial_var_detrended_dn2": round(svar, 3),
                "spatial_std_detrended_dn": round(float(np.sqrt(svar)), 3),
                "temporal_var_over_N_dn2": round(pred_tvar, 3),
                "fpn_var_est_dn2": round(fpn_est, 3),
                "fpn_std_est_dn": round(float(np.sqrt(fpn_est)), 3),
            }
        )

    # 5. Plot Figure 2-3: Real Android 17 Phone PTC + FPN vs. Temporal Noise
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#334E68", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=200)
    colors = {100: "#1B6CA8", 400: "#D97706"}
    max_v = 100.0
    for iso_val in (100, 400):
        c = colors[iso_val]
        info = ptc_plot_data[iso_val]
        cm = np.array([p[0] for p in info["clean"]])
        cv = np.array([p[1] for p in info["clean"]])
        if len(cv):
            max_v = max(max_v, float(cv.max()))
        ax1.scatter(
            cm,
            cv,
            color=c,
            s=34,
            alpha=0.88,
            zorder=4,
            label=f"ISO {iso_val} clean (K={info['fit']['K_dn_per_e']:.3f} DN/e⁻, σr={info['fit']['read_std_e']:.1f} e⁻)",
        )
        xs = np.linspace(0, min(W_SPAN, float(cm.max()) * 1.08 if len(cm) else 3500), 100)
        ys = info["fit"]["K_dn_per_e"] * xs + info["fit"]["read_var_dn2"]
        ax1.plot(xs, ys, color=c, lw=1.9, zorder=3)
        cl = [p for p in info["clipped"] if p[2] >= 0.001]
        if cl:
            max_v = max(max_v, max(p[1] for p in cl))
            ax1.scatter(
                [p[0] for p in cl],
                [p[1] for p in cl],
                marker="x",
                s=58,
                lw=1.8,
                color=c,
                zorder=5,
                label=f"ISO {iso_val} clipped (excluded)",
            )
    y_top = max_v * 1.22
    ax1.axvline(W_SPAN, color="#C53030", ls="--", lw=1.1, alpha=0.75)
    ax1.text(W_SPAN - 70, y_top * 0.72, "White limit\nW = 3839 DN", color="#C53030", fontsize=8.2, ha="right", va="top")
    ax1.set_xlabel("Black-subtracted mean m (DN, Gb phase)")
    ax1.set_ylabel("Temporal pair variance Var(I₁−I₂)/2 (DN²)")
    ax1.set_title("A. Android 17 Phone Photon Transfer Curve & Clipping Cliff")
    ax1.set_xlim(-100, W_SPAN * 1.05)
    ax1.set_ylim(-y_top * 0.04, y_top)
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    ns_arr = np.array([r["N"] for r in fpn_rows])
    svar_arr = np.array([r["spatial_var_detrended_dn2"] for r in fpn_rows])
    tvar_arr = np.array([r["temporal_var_over_N_dn2"] for r in fpn_rows])
    fpn_floor = float(np.mean([r["fpn_var_est_dn2"] for r in fpn_rows]))
    ax2.plot(ns_arr, svar_arr, "o-", color="#183B56", lw=2.2, ms=7, label="Measured spatial variance (detrended)")
    ax2.plot(ns_arr, tvar_arr, "s--", color="#2B7A78", lw=1.8, ms=6, label="Predicted random temporal var σ²_t / N")
    ax2.axhline(
        fpn_floor,
        color="#C53030",
        ls=":",
        lw=1.8,
        label=f"FPN floor ≈ {fpn_floor:.1f} DN² (σ_FPN ≈ {np.sqrt(fpn_floor):.1f} DN)",
    )
    for n_i, sv in zip(ns_arr, svar_arr):
        ax2.annotate(f"{sv:.0f}", (n_i, sv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#183B56")
    ax2.set_xticks(ns_arr)
    ax2.set_xlabel("Number of averaged frames N (ISO 400, 10 ms)")
    ax2.set_ylabel("Variance on uniform white patch (DN²)")
    ax2.set_title("B. Multi-Frame Averaging: Random Decay vs. FPN Floor")
    ax2.set_ylim(0, max(float(svar_arr.max()), 1.0) * 1.24)
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.3)
    ptc_fig_path = data_dir / "ch02_ptc_a17.png"
    fig.savefig(ptc_fig_path, dpi=200, facecolor="white")
    plt.close(fig)

    # 6. Plot Figure 2-4: Same-Brightness, Different-Capture Triad (ISO 100 vs 400 vs 1600)
    fig2 = plt.figure(figsize=(11.2, 5.2), dpi=200)
    gs = fig2.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.22)
    mean_triad = float(np.mean([t["mean_dn"] for t in triad]))
    vmax_disp = max(float(np.percentile(triad_crops[0][7], 99)) * 1.15, 500.0)
    for idx, (lbl, exp_ms, iso, m, tstd, snr, snr_db, edge_g, patch_g) in enumerate(triad_crops):
        ax = fig2.add_subplot(gs[0, idx])
        ax.imshow(np.clip(edge_g / vmax_disp, 0, 1), cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax.set_title(
            f"ISO {iso} · {exp_ms:.2f} ms\nMean={m:.0f} DN · σ={tstd:.1f} DN · SNR={snr_db:.1f} dB",
            fontsize=8.8,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    ax_hist = fig2.add_subplot(gs[1, 0:2])
    triad_colors = ["#1B6CA8", "#D97706", "#C53030"]
    max_tstd = max(c[4] for c in triad_crops)
    lo_b = max(0.0, mean_triad - 4.2 * max_tstd)
    hi_b = min(W_SPAN, mean_triad + 4.2 * max_tstd)
    bins = np.linspace(lo_b, hi_b, 75)
    peak_dens = 0.0
    for (lbl, exp_ms, iso, m, tstd, snr, snr_db, _, patch_g), col in zip(triad_crops, triad_colors):
        vals, _, _ = ax_hist.hist(
            patch_g.ravel(),
            bins=bins,
            density=True,
            histtype="step",
            lw=2.0,
            color=col,
            label=f"ISO {iso} @ {exp_ms:.2f} ms (mean {m:.0f} DN, σ={tstd:.1f} DN)",
        )
        peak_dens = max(peak_dens, float(vals.max()))
    ax_hist.set_xlabel("Black-subtracted RAW code value (DN, white patch Gb phase)")
    ax_hist.set_ylabel("Probability density")
    ax_hist.set_title(f"Same Mean Brightness (~{mean_triad:.0f} DN), Widening Noise Distribution")
    ax_hist.set_xlim(lo_b, hi_b)
    ax_hist.set_ylim(0, peak_dens * 1.68)
    ax_hist.grid(True, ls=":", alpha=0.55)
    ax_hist.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    ax_snr = fig2.add_subplot(gs[1, 2])
    x_pos = np.arange(3)
    snr_vals = [t["snr_db"] for t in triad]
    bars = ax_snr.bar(x_pos, snr_vals, color=triad_colors, width=0.55, edgecolor="#183B56")
    for b_bar, val in zip(bars, snr_vals):
        ax_snr.text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.7, f"{val:.1f} dB", ha="center", fontsize=8.2, fontweight="bold")
    ax_snr.set_xticks(x_pos)
    ax_snr.set_xticklabels(["ISO 100\n40 ms", "ISO 400\n10 ms", "ISO 1600\n2.5 ms"], fontsize=8.2)
    ax_snr.set_ylabel("Measured SNR (dB)")
    ax_snr.set_title("≈6 dB Loss per 4× ISO")
    ax_snr.set_ylim(0, max(snr_vals) * 1.22)
    ax_snr.grid(True, axis="y", ls=":", alpha=0.55)

    same_fig_path = data_dir / "ch02_same_brightness_a17.png"
    fig2.savefig(same_fig_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig2)

    if fig_out_dir is not None:
        fig_out_dir.mkdir(parents=True, exist_ok=True)
        for src_p in (ptc_fig_path, same_fig_path):
            (fig_out_dir / src_p.name).write_bytes(src_p.read_bytes())

    cam0 = next(c for c in caps["cameras"] if c["camera_id"] == "0")
    rs_ns = frames[0]["actual"]["SENSOR_ROLLING_SHUTTER_SKEW_ns"]
    rs_ms_val = round(rs_ns / 1e6, 3)
    h_rows = int(frames[0]["files"]["raw_meta"]["height"])
    w_cols = int(frames[0]["files"]["raw_meta"]["width"])
    summary = {
        "device": "Android 17 phone (API 37)",
        "camera_id": "0",
        "raw_resolution": f"{w_cols}x{h_rows}",
        "cfa": "GBRG",
        "bit_depth": 12,
        "black_level": [int(BLACK)] * 4,
        "white_level": int(WHITE),
        "focal_length_mm": round(float(cam0["focal_lengths_mm"][0]), 2),
        "aperture_f": round(float(cam0["apertures"][0]), 2),
        "rolling_shutter_skew_ms": rs_ms_val,
        "row_period_us": round(rs_ns / 1000.0 / h_rows, 2),
        "frames_captured": len(frames),
        "rois": {k: list(v) for k, v in ROIS.items()},
        "ptc_fits": ptc_fits,
        "same_brightness_triad": triad,
        "fpn_burst_iso400_10ms": fpn_rows,
    }
    (data_dir / "ch02_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # 7. Write CH02_REPORT.md
    iso100_gb = ptc_fits["iso_100"]["Gb"]
    iso400_gb = ptc_fits["iso_400"]["Gb"]
    report_lines = [
        "# Chapter 02 Real-Device Sensor & Noise Characterization Report (Android 17 Phone, API 37)",
        "",
        f"- **Device:** `{summary['device']}` (`{w_cols}×{h_rows}`, `12-bit GBRG`, `black=256`, `white=4095`, `W=3839 DN`)",
        f"- **Optics & Readout:** `f = {summary['focal_length_mm']:.2f} mm`, `f/{summary['aperture_f']:.2f}`, rolling-shutter skew `= {summary['rolling_shutter_skew_ms']:.2f} ms` (`{summary['row_period_us']:.2f} µs/row` across `{h_rows}` rows)",
        f"- **Dataset:** {len(frames)} full-resolution `RAW_SENSOR` frames (temporal pairs at ISO 100 & ISO 400, same-brightness triad up to ISO 1600, and an `N=8` FPN burst)",
        "",
        "## 1. Photon Transfer Curve (PTC) — Measured vs. HAL `SENSOR_NOISE_PROFILE` (`Gb` phase)",
        "",
        "| ISO | Clean ROIs | Measured K (DN/e⁻) | Read σ_r (DN / e⁻) | Est. FWC (e⁻) | Est. DR (dB) | Measured S / O (norm.) | HAL S / O (norm.) | Biased K w/ Clipped |",
        "|---:|---:|---:|---:|---:|---:|---|---|---:|",
        f"| 100 | {iso100_gb['clean_points']} | {iso100_gb['K_dn_per_e']:.4f} | {iso100_gb['read_std_dn']:.2f} / {iso100_gb['read_std_e']:.2f} | {iso100_gb['fwc_est_e']:.0f} | {iso100_gb['dr_db_est']:.1f} | `{iso100_gb['S_norm']:.2e}` / `{iso100_gb['O_norm']:.2e}` | `{iso100_gb['hal_S_norm']:.2e}` / `{iso100_gb['hal_O_norm']:.2e}` | {iso100_gb['biased_K_with_clipped']:.4f} |",
        f"| 400 | {iso400_gb['clean_points']} | {iso400_gb['K_dn_per_e']:.4f} | {iso400_gb['read_std_dn']:.2f} / {iso400_gb['read_std_e']:.2f} | {iso400_gb['fwc_est_e']:.0f} | {iso400_gb['dr_db_est']:.1f} | `{iso400_gb['S_norm']:.2e}` / `{iso400_gb['O_norm']:.2e}` | `{iso400_gb['hal_S_norm']:.2e}` / `{iso400_gb['hal_O_norm']:.2e}` | {iso400_gb['biased_K_with_clipped']:.4f} |",
        "",
        "## 2. Same-Brightness, Different-Capture Triad (`white_patch`, `Gb` phase)",
        "",
        "| Setting | Exposure (ms) | ISO | Mean − Black (DN) | Temporal σ (DN) | SNR (linear) | SNR (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in triad:
        report_lines.append(
            f"| `{t['label']}` | {t['exposure_ms']:.2f} | {t['iso']} | {t['mean_dn']:.2f} | {t['temporal_std_dn']:.3f} | {t['snr_linear']:.2f} | {t['snr_db']:.2f} |"
        )
    report_lines += [
        "",
        "## 3. Fixed-Pattern Noise vs. Random Temporal Noise (`ISO 400 @ 10 ms`, `N = 1, 2, 4, 8`)",
        "",
        "| Frames Averaged (N) | Detrended Spatial Var (DN²) | Predicted σ²_temporal / N (DN²) | Residual FPN Var Floor (DN²) | Est. σ_FPN (DN) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in fpn_rows:
        report_lines.append(
            f"| {r['N']} | {r['spatial_var_detrended_dn2']:.3f} | {r['temporal_var_over_N_dn2']:.3f} | {r['fpn_var_est_dn2']:.3f} | {r['fpn_std_est_dn']:.3f} |"
        )
    (data_dir / "CH02_REPORT.md").write_text("\n".join(report_lines) + "\n")
    write_sha256_manifest(data_dir)
    print("Chapter 02 analysis complete ->", data_dir)
    print(json.dumps({"iso_100_Gb": iso100_gb, "iso_400_Gb": iso400_gb, "triad": triad, "fpn": fpn_rows}, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    default_dir = ENG_DIR / "data" / "captures" / "ch02_a17"
    parser = argparse.ArgumentParser(description="Analyze a Chapter 2 capture folder (PTC, same-brightness triad, FPN).")
    parser.add_argument("--data-dir", type=Path, default=default_dir, help="Capture folder (default: the archived ch02_a17)")
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Where to write the figures (default: english/figures-en/ch02 for ch02_a17, otherwise --data-dir)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    fig_dir = args.fig_dir or (ENG_DIR / "figures-en" / "ch02" if data_dir == default_dir.resolve() else data_dir)
    analyze(data_dir, fig_dir)
