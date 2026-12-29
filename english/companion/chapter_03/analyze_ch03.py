#!/usr/bin/env python3
"""Analyze Chapter 03 real-device ISP captures from an Android 17 phone and generate figures, CSVs, and CH03_REPORT.md."""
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
from companion.chapter_03.isp import process, encode_srgb
from capture_common import write_sha256_manifest

BLACK = [256.0, 256.0, 256.0, 256.0]
WHITE = 4095.0
CFA = "GBRG"


def load_raw(data_dir: Path, frame_rec: dict) -> np.ndarray:
    meta = frame_rec["files"]["raw_meta"]
    w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
    buf = np.fromfile(data_dir / frame_rec["files"]["raw16"], dtype=np.uint8)
    return buf[: h * stride].reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)


def stage_mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def aligned_step_profile(luma: np.ndarray, y0: int = 900, y1: int = 1000, x0: int = 2580, x1: int = 2740, half_win: int = 45) -> np.ndarray:
    """Align each horizontal scanline across the vertical black-to-white edge by its 50% midpoint crossing."""
    band = luma[y0:y1, x0:x1]
    mid = 0.5 * (float(band[:, :30].mean()) + float(band[:, -30:].mean()))
    rows = []
    for row in band:
        idx = int(np.argmax(row > mid))
        if half_win <= idx <= (band.shape[1] - half_win):
            rows.append(row[idx - half_win : idx + half_win])
    return np.mean(rows, axis=0)


def analyze(data_dir: Path, fig_out_dir: Path | None = None) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    frames = ledger["frames"]
    by_lbl = {f["label"]: f for f in frames}

    # Reference manual frame: 3B_nr_off_edge_off (15 ms, ISO 200, NR=0, Edge=0)
    f_ref = by_lbl["3B_nr_off_edge_off"]
    wb_raw = f_ref["actual"]["COLOR_CORRECTION_GAINS"]
    gains = (float(wb_raw[0]), 0.5 * (float(wb_raw[1]) + float(wb_raw[2])), float(wb_raw[3]))
    ccm = np.array(f_ref["actual"]["COLOR_CORRECTION_TRANSFORM"], dtype=np.float64).reshape(3, 3)

    raw_full = load_raw(data_dir, f_ref)
    # Even-aligned 512x512 showcase crop spanning color patches, neutral white paper, text, and 2x2 checkerboard edge
    y0, y1, x0, x1 = 260, 772, 1940, 2452
    raw_crop = raw_full[y0:y1, x0:x1]

    # Save a lightweight real 256x256 crop (even-aligned inside raw_crop, spanning color patch + white paper + dark text)
    # and evaluate isp-fault-ablation.csv on this exact 256x256 crop so run_lab_l03.py reproduces Table 3-4 identically.
    cy0, cy1, cx0, cx1 = 340, 596, 1940, 2196
    small_crop = raw_full[cy0:cy1, cx0:cx1]
    np.savez_compressed(
        data_dir / "ch03_raw_crop_256.npz",
        codes=small_crop,
        black=np.array(BLACK, dtype=np.float64),
        white=np.array(WHITE, dtype=np.float64),
        cfa=np.array(CFA),
        wb_gains=np.array(gains, dtype=np.float64),
        ccm=ccm,
        crop_origin_yx=np.array([cy0, cx0], dtype=np.int32),
        source_frame=np.array(f_ref["files"]["raw16"]),
    )

    # 1. Stage-by-stage minimal teaching ISP on ch03_raw_crop_256.npz + single-setting fault ablations
    base = process(small_crop, BLACK, WHITE, CFA, gains=gains, matrix=ccm)
    faults = {
        "wrong_black_512": process(small_crop, [512.0] * 4, WHITE, CFA, gains=gains, matrix=ccm),
        "wrong_phase_GRBG": process(small_crop, BLACK, WHITE, "GRBG", gains=gains, matrix=ccm),
        "skip_wb_ccm": process(small_crop, BLACK, WHITE, CFA, gains=(1.0, 1.0, 1.0), matrix=np.eye(3)),
        "skip_srgb_gamma": {**base, "display_rgb": np.clip(base["linear_output_rgb"], 0.0, 1.0)},
    }

    stage_keys = ["normalized_mosaic", "camera_rgb", "balanced_rgb", "linear_output_rgb", "display_rgb"]
    fault_table = []
    for fname, res in faults.items():
        row = {"fault": fname}
        first_stage = None
        for sk in stage_keys:
            err = stage_mae(res[sk], base[sk])
            row[sk] = round(err, 6)
            if first_stage is None and err > 1e-9:
                first_stage = sk
        row["first_difference_stage"] = first_stage
        fault_table.append(row)

    with (data_dir / "isp-fault-ablation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["fault", "first_difference_stage"] + stage_keys)
        writer.writeheader()
        writer.writerows(fault_table)

    # 2. Real Hardware ISP NR x Edge ablation (4 JPEGs at identical 14.99 ms, ISO 200, locked WB/CCM)
    hw_labels = ["3B_nr_off_edge_off", "3B_nr_hq_edge_off", "3B_nr_off_edge_hq", "3B_nr_hq_edge_hq"]
    hw_rows = []
    edge_profiles = {}
    for lbl in hw_labels:
        f = by_lbl[lbl]
        im = np.asarray(Image.open(data_dir / f["files"]["jpeg"]), dtype=np.float64)
        luma = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
        flat = luma[340:420, 2750:2850]
        prof = aligned_step_profile(luma, 900, 1000, 2580, 2740, half_win=45)
        edge_profiles[lbl] = prof
        black_plat = float(prof[:30].mean())
        white_plat = float(prof[-30:].mean())
        overshoot = float(prof.max() - white_plat)
        undershoot = float(black_plat - prof.min())
        max_grad = float(np.max(np.abs(np.diff(prof))))
        tex_std = float(luma[1350:1650, 1400:2200].std())
        hw_rows.append(
            {
                "label": lbl,
                "nr_mode": int(f["actual"]["NOISE_REDUCTION_MODE"]),
                "edge_mode": int(f["actual"]["EDGE_MODE"]),
                "flat_std_luma": round(float(flat.std()), 3),
                "max_edge_grad": round(max_grad, 2),
                "overshoot_dn": round(overshoot, 2),
                "undershoot_dn": round(undershoot, 2),
                "texture_std_luma": round(tex_std, 2),
                "jpeg_kib": round(f["files"]["jpeg_bytes"] / 1024.0, 1),
            }
        )

    with (data_dir / "hw-isp-ablation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(hw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hw_rows)

    # 3. Processing Over-Range vs. RAW Saturation check (3C_iso200_20ms_clean vs 3C_iso200_60ms_overrange)
    overrange_rows = []
    for lbl in ["3C_iso200_20ms_clean", "3C_iso200_60ms_overrange"]:
        f = by_lbl[lbl]
        raw_c = load_raw(data_dir, f)[y0:y1, x0:x1]
        st = process(raw_c, BLACK, WHITE, CFA, gains=gains, matrix=ccm)
        raw_sat_mask = ~st["raw_valid"]
        wb_over_mask = np.any(st["balanced_rgb"] > 1.0, axis=-1)
        ccm_over_mask = np.any(st["linear_output_rgb"] > 1.0, axis=-1)
        ccm_neg_mask = np.any(st["linear_output_rgb"] < 0.0, axis=-1)
        raw_valid_but_proc_over = (~raw_sat_mask) & (wb_over_mask | ccm_over_mask)
        overrange_rows.append(
            {
                "label": lbl,
                "exposure_ms": round(f["actual"]["SENSOR_EXPOSURE_TIME_ns"] / 1e6, 2),
                "raw_saturated_pct": round(float(raw_sat_mask.mean() * 100.0), 3),
                "wb_over_1_pct": round(float(wb_over_mask.mean() * 100.0), 3),
                "ccm_over_1_pct": round(float(ccm_over_mask.mean() * 100.0), 3),
                "raw_valid_yet_over_1_pct": round(float(raw_valid_but_proc_over.mean() * 100.0), 3),
                "ccm_negative_pct": round(float(ccm_neg_mask.mean() * 100.0), 3),
            }
        )

    # 4. Figure 3-4: Stage-by-Stage Minimal Teaching ISP on Real Android 17 RAW + Fault Injection Grid
    vis_gain = 1.65
    base_v = process(raw_crop, BLACK, WHITE, CFA, gains=tuple(g * vis_gain for g in gains), matrix=ccm)
    wb_only_v = process(raw_crop, BLACK, WHITE, CFA, gains=tuple(g * vis_gain for g in gains), matrix=np.eye(3))
    demosaic_v = process(raw_crop, BLACK, WHITE, CFA, gains=(vis_gain, vis_gain, vis_gain), matrix=np.eye(3))
    f_blk_v = process(raw_crop, [512.0] * 4, WHITE, CFA, gains=tuple(g * vis_gain for g in gains), matrix=ccm)
    f_pha_v = process(raw_crop, BLACK, WHITE, "GRBG", gains=tuple(g * vis_gain for g in gains), matrix=ccm)

    hw_im = np.asarray(Image.open(data_dir / f_ref["files"]["jpeg"]))

    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": "#334E68", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.0), dpi=200)
    top_panels = [
        ("1. Normalized RAW\n(GBRG mosaic, linear)", np.clip(base_v["normalized_mosaic"] * vis_gain * 1.4, 0, 1), "gray"),
        ("2. Bilinear Demosaic\n(camera RGB, no WB/CCM)", np.clip(encode_srgb(demosaic_v["camera_rgb"]), 0, 1), None),
        (f"3. White Balance\n(Camera2 gains {gains[0]:.2f}/1.00/{gains[2]:.2f})", np.clip(encode_srgb(wb_only_v["balanced_rgb"]), 0, 1), None),
        ("4. CCM + sRGB\n(baseline teaching ISP)", np.clip(base_v["display_rgb"], 0, 1), None),
    ]
    bot_panels = [
        ("Fault A: Wrong Black\n(b=512 vs 256; 1st err: Stage 1)", np.clip(f_blk_v["display_rgb"], 0, 1), None),
        ("Fault B: Wrong Phase\n(GRBG vs GBRG; 1st err: Stage 2)", np.clip(f_pha_v["display_rgb"], 0, 1), None),
        ("Fault C: Skip sRGB\n(linear display; 1st err: Stage 5)", np.clip(base_v["linear_output_rgb"], 0, 1), None),
        ("Hardware ISP JPEG\n(same shot, NR=OFF, Edge=OFF)", hw_im[108:620, 1956:2468], None),
    ]
    for ax, (title, img_arr, cmap) in zip(axes[0], top_panels):
        ax.imshow(img_arr, cmap=cmap)
        ax.set_title(title, fontsize=8.4)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, (title, img_arr, cmap) in zip(axes[1], bot_panels):
        ax.imshow(img_arr, cmap=cmap)
        ax.set_title(title, fontsize=8.4)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Chapter 03 Interpretable Minimal ISP Stages & Single-Setting Fault Diagnosis (Android 17 Phone RAW)",
        fontsize=10.3,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    stages_fig_path = data_dir / "ch03_isp_stages_a17.png"
    fig.savefig(stages_fig_path, dpi=200, facecolor="white")
    plt.close(fig)

    # 5. Figure 3-5: Hardware ISP NR x Edge Ablation (Edge Overshoot + Flat Noise vs Edge Gradient)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=200)
    styles = {
        "3B_nr_off_edge_off": ("#1B6CA8", "-", "NR=OFF, Edge=OFF (baseline)"),
        "3B_nr_hq_edge_off": ("#2B7A78", "--", "NR=HQ, Edge=OFF"),
        "3B_nr_off_edge_hq": ("#C53030", "-", "NR=OFF, Edge=HQ (overshoot)"),
        "3B_nr_hq_edge_hq": ("#D97706", "-.", "NR=HQ, Edge=HQ (combined)"),
    }
    x_px = np.arange(len(next(iter(edge_profiles.values())))) - 45
    for lbl in hw_labels:
        col, ls, label_txt = styles[lbl]
        ax1.plot(x_px, edge_profiles[lbl], color=col, ls=ls, lw=1.9, label=label_txt)
    ax1.set_xlim(-22, 22)
    ax1.set_ylim(25, 265)
    ax1.set_xlabel("Aligned horizontal pixel offset across black→white target edge")
    ax1.set_ylabel("Hardware ISP JPEG luminance (0–255)")
    ax1.set_title("A. Step-Edge Profile: Sharpening Slope & Overshoot")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    x_idx = np.arange(len(hw_rows))
    flat_vals = [r["flat_std_luma"] for r in hw_rows]
    grad_vals = [r["max_edge_grad"] for r in hw_rows]
    over_vals = [r["overshoot_dn"] for r in hw_rows]
    w_bar = 0.34
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x_idx - w_bar / 2, flat_vals, width=w_bar, color="#1B6CA8", edgecolor="#183B56", label="Flat-patch noise σ (left)")
    b2 = ax2_r.bar(x_idx + w_bar / 2, grad_vals, width=w_bar, color="#D97706", edgecolor="#7B341E", label="Max edge gradient DN/px (right)")
    for bar, v in zip(b1, flat_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.8, color="#1B6CA8", fontweight="bold")
    for bar, v, ov in zip(b2, grad_vals, over_vals):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}\n(+{ov:.2f})", ha="center", fontsize=7.2, color="#9C4221", fontweight="bold")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["NR OFF\nEdge OFF", "NR HQ\nEdge OFF", "NR OFF\nEdge HQ", "NR HQ\nEdge HQ"], fontsize=8.0)
    ax2.set_ylabel("Flat white-patch noise σ (DN)", color="#1B6CA8")
    ax2_r.set_ylabel("Max step-edge gradient DN/px (+overshoot)", color="#9C4221")
    ax2.set_ylim(0, 4.1)
    ax2_r.set_ylim(0, 105)
    ax2.set_title("B. Hardware ISP Trade-Off: Noise vs. Edge Crispness")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig2.tight_layout(pad=1.3)
    hw_fig_path = data_dir / "ch03_hw_isp_ablation_a17.png"
    fig2.savefig(hw_fig_path, dpi=200, facecolor="white")
    plt.close(fig2)

    if fig_out_dir is not None:
        fig_out_dir.mkdir(parents=True, exist_ok=True)
        for src_p in (stages_fig_path, hw_fig_path):
            (fig_out_dir / src_p.name).write_bytes(src_p.read_bytes())

    summary = {
        "device": "Android 17 phone (API 37)",
        "frames_captured": len(frames),
        "raw_contract": {
            "width": 4080,
            "height": 3064,
            "bits": 12,
            "cfa": CFA,
            "black_level": [256, 256, 256, 256],
            "white_level": 4095,
            "crop_256_origin_yx": [cy0, cx0],
            "crop_512_origin_yx": [y0, x0],
        },
        "wb_gains_rgb": [round(g, 4) for g in gains],
        "ccm_3x3": np.round(ccm, 4).tolist(),
        "ccm_row_sums": [round(float(s), 4) for s in ccm.sum(axis=1)],
        "fault_ablation": fault_table,
        "hw_isp_ablation": hw_rows,
        "overrange_check": overrange_rows,
    }
    (data_dir / "ch03_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report_lines = [
        "# Chapter 03 Real-Device Interpretable ISP & Hardware Ablation Report (`ch03_a17`)",
        "",
        f"- **Device:** `{summary['device']}` (`4080×3064` `12-bit GBRG` `RAW_SENSOR` + `DNG` + `4080×3064` `JPEG` + `1280×720` `YUV_420_888`)",
        f"- **Locked Camera2 Color Contract:** `WB gains (R, G, B) = {summary['wb_gains_rgb']}`, `CCM row sums = {summary['ccm_row_sums']}`",
        "",
        "## 1. Teaching ISP Single-Setting Fault Diagnosis (`ch03_raw_crop_256.npz`, `256×256` Real RAW Crop)",
        "",
        "| Fault Condition | First Difference Stage | Normalized RAW MAE | Camera RGB MAE | Balanced RGB MAE | Linear CCM MAE | Display sRGB MAE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in fault_table:
        report_lines.append(
            f"| `{r['fault']}` | `{r['first_difference_stage']}` | {r['normalized_mosaic']:.5f} | {r['camera_rgb']:.5f} | {r['balanced_rgb']:.5f} | {r['linear_output_rgb']:.5f} | {r['display_rgb']:.5f} |"
        )
    report_lines += [
        "",
        "## 2. Hardware ISP `NR` × `Edge` Ablation (`14.99 ms`, `ISO 200`, Locked WB/CCM)",
        "",
        "| Condition | NR Mode | Edge Mode | Flat-Patch σ (DN) | Max Edge Grad (DN/px) | Overshoot (DN) | Undershoot (DN) | Texture σ (DN) | JPEG (KiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in hw_rows:
        report_lines.append(
            f"| `{r['label']}` | {r['nr_mode']} | {r['edge_mode']} | {r['flat_std_luma']:.2f} | {r['max_edge_grad']:.2f} | {r['overshoot_dn']:.2f} | {r['undershoot_dn']:.2f} | {r['texture_std_luma']:.2f} | {r['jpeg_kib']:.1f} |"
        )
    report_lines += [
        "",
        "## 3. RAW Saturation vs. Linear Processing Over-Range (`ISO 200`, `512×512` Chart Crop)",
        "",
        "| Shot | Exp (ms) | RAW Saturated (%) | WB Over-1 (%) | CCM Over-1 (%) | RAW-Valid Yet Over-1 (%) | CCM Negative (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in overrange_rows:
        report_lines.append(
            f"| `{r['label']}` | {r['exposure_ms']:.2f} | {r['raw_saturated_pct']:.2f}% | {r['wb_over_1_pct']:.2f}% | {r['ccm_over_1_pct']:.2f}% | {r['raw_valid_yet_over_1_pct']:.2f}% | {r['ccm_negative_pct']:.2f}% |"
        )
    (data_dir / "CH03_REPORT.md").write_text("\n".join(report_lines) + "\n")
    write_sha256_manifest(data_dir)
    print("Chapter 03 analysis complete ->", data_dir)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    default_dir = ENG_DIR / "data" / "captures" / "ch03_a17"
    parser = argparse.ArgumentParser(description="Analyze a Chapter 3 capture folder (ISP stages, fault ablation, hardware NR/Edge).")
    parser.add_argument("--data-dir", type=Path, default=default_dir, help="Capture folder (default: the archived ch03_a17)")
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Where to write the figures (default: english/figures-en/ch03 for ch03_a17, otherwise --data-dir)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    fig_dir = args.fig_dir or (ENG_DIR / "figures-en" / "ch03" if data_dir == default_dir.resolve() else data_dir)
    analyze(data_dir, fig_dir)
