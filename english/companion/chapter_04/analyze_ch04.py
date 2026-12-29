#!/usr/bin/env python3
"""Analyze Chapter 04 real-device AF sweep & VCM step response from an Android 17 phone and generate figures, CSVs, and CH04_REPORT.md."""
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
from companion.chapter_04.autofocus import focus_score, full_scan, coarse_to_fine
from capture_common import write_sha256_manifest

BLACK = 256.0
WHITE = 4095.0
W_SPAN = WHITE - BLACK

# Half-res (1532x2040) linear Gb (GBRG [0::2, 0::2]) ROIs matching two depth planes & weak-texture target
RAW_ROIS = {
    "crosshair": (780, 1010, 560, 960),    # printed chart crosshair (farther plane, ~2.9 D)
    "near_obj":  (950, 1320, 1300, 1740),  # foreground object on desk (closer plane, ~4.9 D)
    "white":     (360, 420, 1295, 1380),   # uniform white chart patch interior (weak texture)
}

# Matching ROIs in 4080x3064 hardware-sharpened JPEG
JPEG_ROIS = {
    "crosshair": (1560, 2020, 1120, 1920),
    "near_obj":  (1900, 2640, 2600, 3480),
    "white":     (720, 840, 2590, 2760),
}


def load_raw_gb(data_dir: Path, frame_rec: dict) -> np.ndarray:
    meta = frame_rec["files"]["raw_meta"]
    w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
    raw = np.fromfile(data_dir / frame_rec["files"]["raw16"], dtype=np.uint8)[: h * stride].reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)
    return (raw[0::2, 0::2].astype(np.float64) - BLACK) / W_SPAN


def load_jpeg_luma(data_dir: Path, frame_rec: dict) -> np.ndarray:
    im = np.asarray(Image.open(data_dir / frame_rec["files"]["jpeg"]), dtype=np.float64) / 255.0
    return 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]


def analyze(data_dir: Path, fig_out_dir: Path | None = None) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    frames = ledger["frames"]
    t0_ns = frames[0]["actual"]["SENSOR_TIMESTAMP_ns"]
    auto_af_d = float(ledger.get("baseline_auto_focus_diopters") or frames[0]["actual"]["LENS_FOCUS_DISTANCE"])

    all_trace = []
    for f in frames:
        a = f["actual"]
        gb = load_raw_gb(data_dir, f)
        jl = load_jpeg_luma(data_dir, f)
        cy0, cy1, cx0, cx1 = RAW_ROIS["crosshair"]
        ny0, ny1, nx0, nx1 = RAW_ROIS["near_obj"]
        wy0, wy1, wx0, wx1 = RAW_ROIS["white"]
        jcy0, jcy1, jcx0, jcx1 = JPEG_ROIS["crosshair"]
        jny0, jny1, jnx0, jnx1 = JPEG_ROIS["near_obj"]
        jwy0, jwy1, jwx0, jwx1 = JPEG_ROIS["white"]
        rec = {
            "index": f["index"],
            "label": f["label"],
            "requested_diopters": round(float(f["requested"].get("focus_diopters", -1.0)), 3),
            "actual_diopters": round(float(a.get("LENS_FOCUS_DISTANCE", -1.0)), 4),
            "lens_state": int(a.get("LENS_STATE", -1)),
            "af_state": int(a.get("CONTROL_AF_STATE", -1)),
            "dt_ms": round((a["SENSOR_TIMESTAMP_ns"] - t0_ns) / 1e6, 1),
            "crosshair_raw": round(focus_score(gb[cy0:cy1, cx0:cx1]) * 1e4, 5),
            "near_obj_raw": round(focus_score(gb[ny0:ny1, nx0:nx1]) * 1e4, 5),
            "white_raw": round(focus_score(gb[wy0:wy1, wx0:wx1]) * 1e4, 5),
            "crosshair_jpeg": round(focus_score(jl[jcy0:jcy1, jcx0:jcx1]) * 1e4, 5),
            "near_obj_jpeg": round(focus_score(jl[jny0:jny1, jnx0:jnx1]) * 1e4, 5),
            "white_jpeg": round(focus_score(jl[jwy0:jwy1, jwx0:jwx1]) * 1e4, 5),
        }
        all_trace.append(rec)

    # Settled sweep frames (4B_*, LENS_STATE == 0)
    sweep_settled = [r for r in all_trace if r["label"].startswith("4B_") and r["lens_state"] == 0]
    sweep_first_moving = [all_trace[i - 1] for i in range(2, 58, 4)]  # 1st frame (f01, LENS_STATE=1) after each 4B cmd
    step_rows = [r for r in all_trace if r["index"] >= 57]  # F57 (settled 9.49 D) + 4C step jumps (F58..F65)

    with (data_dir / "af-sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweep_settled[0].keys()))
        w.writeheader()
        w.writerows(sweep_settled)

    with (data_dir / "vcm-step-response.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_trace[0].keys()))
        w.writeheader()
        w.writerows(all_trace)

    # Run CDAF search algorithms on settled real sweep
    pos = [r["actual_diopters"] for r in sweep_settled]
    search_results = {}
    for roi_key in ("crosshair_raw", "near_obj_raw", "white_raw", "crosshair_jpeg"):
        sc = [r[roi_key] for r in sweep_settled]
        search_results[roi_key] = {
            "full_scan": full_scan(pos, sc, sep_threshold=0.55),
            "coarse_to_fine": coarse_to_fine(pos, sc, sep_threshold=0.55),
        }

    # Check what happens if a buggy controller attributes the 1st MOVING frame (f01) to requested_diopters
    req_pos_bug = [r["requested_diopters"] for r in sweep_first_moving]
    bug_cross = full_scan(req_pos_bug, [r["crosshair_raw"] for r in sweep_first_moving], sep_threshold=0.55)
    bug_near = full_scan(req_pos_bug, [r["near_obj_raw"] for r in sweep_first_moving], sep_threshold=0.55)

    # Plot Figure 4-4: Real Android 17 Phone CDAF Curves (Dual-Depth + Weak Texture) & VCM 2-Frame Delay Step Response
    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#334E68", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=200)

    c_raw = np.array([r["crosshair_raw"] for r in sweep_settled])
    n_raw = np.array([r["near_obj_raw"] for r in sweep_settled])
    w_raw = np.array([r["white_raw"] for r in sweep_settled])
    c_jpg = np.array([r["crosshair_jpeg"] for r in sweep_settled])
    pos_arr = np.array(pos)

    ax1.plot(pos_arr, c_raw / c_raw.max(), "o-", color="#1B6CA8", lw=2.1, ms=5.5,
             label=f"Crosshair ROI — RAW (peak {search_results['crosshair_raw']['full_scan']['best_position']:.2f} D, vtx {search_results['crosshair_raw']['full_scan']['parabolic_vertex']:.2f} D)")
    ax1.plot(pos_arr, n_raw / n_raw.max(), "s-", color="#D97706", lw=2.1, ms=5.5,
             label=f"Near object ROI — RAW (peak {search_results['near_obj_raw']['full_scan']['best_position']:.2f} D, vtx {search_results['near_obj_raw']['full_scan']['parabolic_vertex']:.2f} D)")
    ax1.plot(pos_arr, w_raw / c_raw.max(), "^:", color="#64748B", lw=1.7, ms=5.0,
             label="White patch ROI — RAW (weak texture, sep=0.20)")
    ax1.plot(pos_arr, c_jpg / c_jpg.max(), "--", color="#2B7A78", lw=1.5, alpha=0.85,
             label=f"Crosshair ROI — HW-sharpened JPEG (peak {search_results['crosshair_jpeg']['full_scan']['best_position']:.2f} D)")
    ax1.axvline(auto_af_d, color="#C53030", ls="-.", lw=1.4, label=f"Auto-AF lock ({auto_af_d:.2f} D, favors chart)")
    ax1.set_xlabel("Returned LENS_FOCUS_DISTANCE (diopters, 1/m)")
    ax1.set_ylabel("Normalized gradient-energy focus score (Eq. 4-2)")
    ax1.set_title("A. Real Android 17 Phone CDAF Curves: Dual-Depth & Weak Texture")
    ax1.set_xlim(-0.2, 9.8)
    ax1.set_ylim(0, 1.38)
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94)

    # Panel B: VCM Step Response (9.49 D -> 3.00 D -> 9.49 D, frames F57..F65)
    step_k = np.arange(len(step_rows))
    req_s = [r["requested_diopters"] for r in step_rows]
    act_s = [r["actual_diopters"] for r in step_rows]
    ls_s = [r["lens_state"] for r in step_rows]
    sharp_s = [r["crosshair_raw"] for r in step_rows]

    ax2_r = ax2.twinx()
    ax2.step(step_k, req_s, where="post", color="#64748B", ls="--", lw=1.7, label="Requested focus_diopters (D)")
    ax2.plot(step_k, act_s, "o-", color="#1B6CA8", lw=2.0, ms=5.8, label="Returned LENS_FOCUS_DISTANCE (D)")
    mov_idx = [k for k, s in zip(step_k, ls_s) if s == 1]
    mov_val = [act_s[k] for k in mov_idx]
    ax2.scatter(mov_idx, mov_val, s=130, facecolors="none", edgecolors="#C53030", linewidths=2.0, zorder=6,
                label="LENS_STATE = MOVING (1) — reject!")
    ax2_r.plot(step_k, sharp_s, "s-.", color="#D97706", lw=2.0, ms=5.8, label="Crosshair RAW focus score ×10⁴ (right)")
    ax2.set_xticks(step_k)
    ax2.set_xticklabels([f"F{r['index']}" for r in step_rows], fontsize=8.0)
    med_dt = float(np.median(np.diff([r["dt_ms"] for r in all_trace[1:]])))
    ax2.set_xlabel(f"Consecutive Camera2 capture frames (~{med_dt:.0f} ms/frame)")
    ax2.set_ylabel("Focus position (diopters)", color="#1B6CA8")
    ax2_r.set_ylabel("Linear RAW focus score (×10⁴)", color="#B45309")
    ax2.set_ylim(-0.5, 14.8)
    ax2_r.set_ylim(0, 7.6)
    ax2.set_title("B. Real VCM 2-Frame Optical Delay & LENS_STATE Settling")
    ax2.grid(True, ls=":", alpha=0.55)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)

    fig.tight_layout(pad=1.3)
    curves_fig = data_dir / "ch04_af_curves_a17.png"
    fig.savefig(curves_fig, dpi=200, facecolor="white")
    plt.close(fig)

    # Plot Figure 4-5: Visual Focus Stack Crops (Crosshair vs. Near Object across 4 Settled Diopters)
    # Pick settled frames at 0.00 D (idx 5), 3.00 D (idx 29), 5.00 D (idx 45), 9.49 D (idx 57)
    pick_indices = [5, 29, 45, 57]
    fig2, axes = plt.subplots(2, 4, figsize=(11.6, 5.4), dpi=200)
    for col, f_idx in enumerate(pick_indices):
        f_rec = frames[f_idx - 1]
        t_rec = all_trace[f_idx - 1]
        gb = load_raw_gb(data_dir, f_rec)
        d_val = t_rec["actual_diopters"]
        c_crop = np.clip(gb[780:1010, 560:960] * 2.5, 0, 1) ** (1 / 2.2)
        n_crop = np.clip(gb[950:1320, 1300:1740] * 2.5, 0, 1) ** (1 / 2.2)

        axes[0, col].imshow(c_crop, cmap="gray", vmin=0, vmax=1)
        tag_c = " ★ PEAK" if f_idx == 29 else ""
        axes[0, col].set_title(f"{d_val:.2f} D{tag_c}\nCrosshair score={t_rec['crosshair_raw']:.3f}", fontsize=8.4,
                               fontweight="bold" if f_idx == 29 else "normal",
                               color="#1B6CA8" if f_idx == 29 else "#102A43")
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])

        axes[1, col].imshow(n_crop, cmap="gray", vmin=0, vmax=1)
        tag_n = " ★ PEAK" if f_idx == 45 else ""
        axes[1, col].set_title(f"{d_val:.2f} D{tag_n}\nNear object score={t_rec['near_obj_raw']:.3f}", fontsize=8.4,
                               fontweight="bold" if f_idx == 45 else "normal",
                               color="#B45309" if f_idx == 45 else "#102A43")
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])

    axes[0, 0].set_ylabel("Printed Chart ROI\n(farther, ~2.9 D)", fontsize=8.8, fontweight="bold")
    axes[1, 0].set_ylabel("Foreground Object ROI\n(closer, ~4.9 D)", fontsize=8.8, fontweight="bold")
    fig2.suptitle("Real Android 17 Phone Linear RAW Focus Stack: Dual-Depth Separation (3.00 D vs. 5.00 D)", fontsize=10.3, fontweight="bold", y=0.98)
    fig2.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.03, wspace=0.08, hspace=0.34)
    crops_fig = data_dir / "ch04_af_crops_a17.png"
    fig2.savefig(crops_fig, dpi=200, facecolor="white")
    plt.close(fig2)

    if fig_out_dir is not None:
        fig_out_dir.mkdir(parents=True, exist_ok=True)
        for p in (curves_fig, crops_fig):
            (fig_out_dir / p.name).write_bytes(p.read_bytes())

    summary = {
        "device": "Android 17 phone (API 37)",
        "frames_captured": len(frames),
        "median_frame_interval_ms": round(med_dt, 1),
        "baseline_auto_af_diopters": round(auto_af_d, 4),
        "settled_sweep_positions": len(sweep_settled),
        "rejected_moving_4b_frames": sum(1 for r in all_trace if r["label"].startswith("4B_") and r["lens_state"] == 1),
        "search_results": search_results,
        "unsettled_attribution_bug": {
            "crosshair_apparent_peak_D": bug_cross["best_position"],
            "crosshair_apparent_vertex_D": bug_cross["parabolic_vertex"],
            "near_obj_apparent_peak_D": bug_near["best_position"],
            "near_obj_apparent_vertex_D": bug_near["parabolic_vertex"],
            "note": "Attributing 1st LENS_STATE=1 frame (f01) to requested_diopters shifts crosshair to 0.00 D (from stale Auto-AF frame) and near_obj from 5.00 D to 6.00 D (+1.00 D error)!",
        },
        "vcm_step_9p5_to_3p0": [r for r in step_rows if r["index"] in (57, 58, 59, 60, 61)],
        "vcm_step_3p0_to_9p5": [r for r in step_rows if r["index"] in (61, 62, 63, 64, 65)],
    }
    (data_dir / "ch04_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cr_fs = search_results["crosshair_raw"]["full_scan"]
    cr_cf = search_results["crosshair_raw"]["coarse_to_fine"]
    nr_fs = search_results["near_obj_raw"]["full_scan"]
    nr_cf = search_results["near_obj_raw"]["coarse_to_fine"]
    wh_fs = search_results["white_raw"]["full_scan"]
    cj_fs = search_results["crosshair_jpeg"]["full_scan"]

    report_lines = [
        f"# Chapter 04 Real-Device Autofocus & VCM Control Report (`{data_dir.name}`)",
        "",
        f"- **Device:** `{summary['device']}` (`4080×3064` 12-bit `GBRG` `RAW_SENSOR` + `4080×3064` `JPEG`, manual `LENS_FOCUS_DISTANCE` `0.0–9.52 D`)",
        f"- **Hardware Auto-AF Converged Position:** `{auto_af_d:.2f} D` (locked onto farther printed chart plane, vertex `{cr_fs['parabolic_vertex']:.2f} D`)",
        f"- **Dataset:** {len(frames)} frames (`1` auto-AF baseline, `14×4 = 56` focus sweep frames yielding `14` settled + `42` moving frames, `8` VCM step-jump frames)",
        "",
        "## 1. Real-Device CDAF Search Comparison Across Fixed ROIs (`14` Settled Diopters)",
        "",
        "| ROI / Stream | Strategy | Search Obs. | Peak Diopter (D) | Parabolic Vertex (D) | Separability | AF Decision State |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| Crosshair (Linear RAW) | Full scan | {cr_fs['search_observations']} | {cr_fs['best_position']:.2f} | {cr_fs['parabolic_vertex']:.2f} | {cr_fs['separability']:.3f} | `{cr_fs['state']}` |",
        f"| Crosshair (Linear RAW) | Coarse-to-fine | {cr_cf['search_observations']} | {cr_cf['best_position']:.2f} | {cr_cf['parabolic_vertex']:.2f} | {cr_cf['separability']:.3f} | `{cr_cf['state']}` |",
        f"| Near Object (Linear RAW) | Full scan | {nr_fs['search_observations']} | {nr_fs['best_position']:.2f} | {nr_fs['parabolic_vertex']:.2f} | {nr_fs['separability']:.3f} | `{nr_fs['state']}` |",
        f"| Near Object (Linear RAW) | Coarse-to-fine | {nr_cf['search_observations']} | {nr_cf['best_position']:.2f} | {nr_cf['parabolic_vertex']:.2f} | {nr_cf['separability']:.3f} | `{nr_cf['state']}` |",
        f"| White Patch (Linear RAW) | Full scan | {wh_fs['search_observations']} | {wh_fs['best_position']:.2f} | {wh_fs['parabolic_vertex']:.2f} | {wh_fs['separability']:.3f} | `{wh_fs['state']}` |",
        f"| Crosshair (HW-Sharpened JPEG) | Full scan | {cj_fs['search_observations']} | {cj_fs['best_position']:.2f} | {cj_fs['parabolic_vertex']:.2f} | {cj_fs['separability']:.3f} | `{cj_fs['state']}` |",
        "",
        "## 2. Real VCM Actuator 2-Frame Optical Delay & Settling Trace (`9.49 D -> 3.00 D` Step Jump)",
        "",
        "| Frame | Requested (D) | Returned `LENS_FOCUS_DISTANCE` (D) | `LENS_STATE` | Crosshair Score (×10⁴) | Near Obj. Score (×10⁴) | Interpretation |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    notes = {
        57: "Settled start at 9.49 D",
        58: "**Wait 1 (`MOVING`) — optically still at 9.49 D despite metadata echoing 3.00 D**",
        59: "**Wait 2 (`MOVING`) — still optically at 9.49 D (2-frame optical delay)**",
        60: "Frame 3 (`MOVING`) — arrived at 3.00 D with slight overshoot (+4.0%)",
        61: "First `STATIONARY` frame — optically settled plateau",
    }
    for r in summary["vcm_step_9p5_to_3p0"]:
        report_lines.append(
            f"| F{r['index']} | {r['requested_diopters']:.2f} | {r['actual_diopters']:.2f} | {r['lens_state']} | {r['crosshair_raw']:.3f} | {r['near_obj_raw']:.3f} | {notes.get(r['index'], '')} |"
        )
    (data_dir / "CH04_REPORT.md").write_text("\n".join(report_lines) + "\n")
    write_sha256_manifest(data_dir)
    print("Chapter 04 analysis complete ->", data_dir)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    default_dir = ENG_DIR / "data" / "captures" / "ch04_a17"
    parser = argparse.ArgumentParser(description="Analyze a Chapter 4 capture folder (AF sweep, dual-depth ROIs, VCM step response).")
    parser.add_argument("--data-dir", type=Path, default=default_dir, help="Capture folder (default: the archived ch04_a17)")
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Where to write the figures (default: english/figures-en/ch04 for ch04_a17, otherwise --data-dir)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    fig_dir = args.fig_dir or (ENG_DIR / "figures-en" / "ch04" if data_dir == default_dir.resolve() else data_dir)
    analyze(data_dir, fig_dir)
