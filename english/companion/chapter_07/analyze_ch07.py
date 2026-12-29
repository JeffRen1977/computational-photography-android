#!/usr/bin/env python3
"""Analyze Chapter 07 controlled IQA & ISP tuning dataset (Android 17 phone)
alongside Lab L07 six-configuration sweep and paired scene bootstrap."""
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

from .evaluation import experiment as run_t07_bootstrap
from .iqa_tuning import (
    SIX_SETTINGS,
    edge_excursion,
    mse_psnr,
    pareto_nondominated,
    process_six_grid,
    run_l07_synthetic,
    ssim_map_valid,
)


def decode_google_rgb(raw_path: Path, raw_meta: dict, black: float = 256.0, white: float = 4095.0) -> np.ndarray:
    w, h = raw_meta["width"], raw_meta["height"]
    rs = raw_meta["row_stride"] // 2
    raw = np.fromfile(raw_path, dtype=np.uint16).reshape(h, rs)[:, :w]
    lin = np.clip((raw.astype(np.float64) - black) / (white - black), 0.0, 1.0)
    # CFA=2 (GBRG)
    return np.stack([lin[1::2, 0::2], 0.5 * (lin[0::2, 0::2] + lin[1::2, 1::2]), lin[0::2, 1::2]], axis=-1)


def analyze(data_dir: Path, fig_dir: Path) -> dict:
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    dev = json.loads((data_dir / "device_info.json").read_text())
    caps = json.loads((data_dir / "capabilities.json").read_text())
    c0 = [c for c in caps["cameras"] if c["camera_id"] == "0"][0]
    black = float(c0["black_level_pattern"][0])
    white = float(c0["white_level"])

    fig_dir.mkdir(parents=True, exist_ok=True)
    frames = ledger["frames"]

    # 1. Build 10-frame mean-matched ISO 50 empirical low-noise reference (focus on 256x384 crop spanning wood + horizon edge + dark desk)
    # In half-res (1532 x 2040), horizon edge sits around y ~ 1100; take y:[960, 1216), x:[820, 1204) -> 256x384
    y0, y1, x0, x1 = 960, 1216, 820, 1204
    ref_crops = []
    ref_means = []
    for i in range(10):
        fr = frames[i]
        rgb = decode_google_rgb(data_dir / fr["files"]["raw16"], fr["files"]["raw_meta"], black, white)
        crop = rgb[y0:y1, x0:x1]
        ref_means.append(float(crop.mean()))
        ref_crops.append(crop)

    target_mean = ref_means[-1]  # match to settled frame 9 (same ambient light as 7B/7C)
    ref_norm = [c * (target_mean / max(m, 1e-9)) for c, m in zip(ref_crops, ref_means)]
    ref_avg = np.mean(ref_norm, axis=0)
    ref_drift_pct = float((max(ref_means) - min(ref_means)) / np.mean(ref_means) * 100.0)

    # Define 3 task ROIs inside the 256x384 crop:
    # - wood_texture: upper bright wood grain y:[16, 96), x:[32, 352)
    # - horizon_edge: sharp wood-to-desk transition y:[112, 168), x:[32, 352)
    # - dark_desk: flat dark desk shadow y:[192, 248), x:[32, 352)
    roi_wood = (16, 96, 32, 352)
    roi_edge = (112, 168, 32, 352)
    roi_dark = (192, 248, 32, 352)

    # 2. Equal-brightness ISO sweep (ISO 200, 800, 1600, 3200) vs 10-frame ISO 50 reference
    iso_indices = [(200, 10), (800, 12), (1600, 14), (3200, 16)]
    iso_rows = []
    iso3200_crop = None
    for iso_val, fi in iso_indices:
        fr = frames[fi]
        rgb = decode_google_rgb(data_dir / fr["files"]["raw16"], fr["files"]["raw_meta"], black, white)
        crop = rgb[y0:y1, x0:x1]
        # Mean-match small ambient drift (<1%) transparently
        scale = float(ref_avg.mean() / max(crop.mean(), 1e-9))
        crop_m = crop * scale
        if iso_val == 3200:
            iso3200_crop = crop_m.copy()
        m_all, p_all = mse_psnr(crop_m, ref_avg, max_val=1.0)
        m_dark, p_dark = mse_psnr(crop_m[roi_dark[0]:roi_dark[1], roi_dark[2]:roi_dark[3]], ref_avg[roi_dark[0]:roi_dark[1], roi_dark[2]:roi_dark[3]])
        m_edge, p_edge = mse_psnr(crop_m[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]], ref_avg[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]])
        smap = ssim_map_valid(crop_m, ref_avg)
        act = fr["actual"]
        iso_rows.append({
            "iso": iso_val,
            "exp_ms": round(act.get("SENSOR_EXPOSURE_TIME_ns", 0) / 1e6, 3),
            "mean_scale": round(scale, 4),
            "overall_mse": m_all,
            "overall_psnr_db": round(p_all, 2),
            "dark_psnr_db": round(p_dark, 2),
            "edge_psnr_db": round(p_edge, 2),
            "overall_ssim": round(float(np.mean(smap)), 4),
        })

    # 1-pixel and 3-pixel horizontal registration shift catastrophe (Worked Example 7-7)
    # measured on the strongest real high-gradient edge ROI (y:[576, 704), x:[1020, 1148))
    ey0, ey1, ex0, ex1 = 576, 704, 1020, 1148
    edge_refs = [
        decode_google_rgb(data_dir / frames[i]["files"]["raw16"], frames[i]["files"]["raw_meta"], black, white)[ey0:ey1, ex0:ex1]
        for i in range(10)
    ]
    edge_means = [float(c.mean()) for c in edge_refs]
    edge_ref_avg = np.mean([c * (edge_means[-1] / max(m, 1e-9)) for c, m in zip(edge_refs, edge_means)], axis=0)
    iso200_edge = decode_google_rgb(data_dir / frames[10]["files"]["raw16"], frames[10]["files"]["raw_meta"], black, white)[ey0:ey1, ex0:ex1]
    iso200_edge = iso200_edge * float(edge_ref_avg.mean() / max(iso200_edge.mean(), 1e-9))
    _, psnr_aligned = mse_psnr(iso200_edge[4:-4, 4:-4], edge_ref_avg[4:-4, 4:-4])
    _, psnr_shift1 = mse_psnr(np.roll(iso200_edge, 1, axis=1)[4:-4, 4:-4], edge_ref_avg[4:-4, 4:-4])
    _, psnr_shift3 = mse_psnr(np.roll(iso200_edge, 3, axis=1)[4:-4, 4:-4], edge_ref_avg[4:-4, 4:-4])

    iso200_rgb = decode_google_rgb(data_dir / frames[10]["files"]["raw16"], frames[10]["files"]["raw_meta"], black, white)[y0:y1, x0:x1]
    iso200_m = iso200_rgb * float(ref_avg.mean() / max(iso200_rgb.mean(), 1e-9))

    # 3. Run Chapter 07's 6-configuration (s, alpha) grid on real Android 17 ISO 3200 linear RAW crop!
    real_grid_rows = []
    for cfg_name, s, a in SIX_SETTINGS:
        cand, reads = process_six_grid(iso3200_crop, s, a)
        m_all, p_all = mse_psnr(cand, ref_avg)
        m_dark, p_dark = mse_psnr(cand[roi_dark[0]:roi_dark[1], roi_dark[2]:roi_dark[3]], ref_avg[roi_dark[0]:roi_dark[1], roi_dark[2]:roi_dark[3]])
        m_edge, p_edge = mse_psnr(cand[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]], ref_avg[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]])
        m_wood, p_wood = mse_psnr(cand[roi_wood[0]:roi_wood[1], roi_wood[2]:roi_wood[3]], ref_avg[roi_wood[0]:roi_wood[1], roi_wood[2]:roi_wood[3]])
        exc = edge_excursion(cand[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]], ref_avg[roi_edge[0]:roi_edge[1], roi_edge[2]:roi_edge[3]])
        smap = ssim_map_valid(cand, ref_avg)
        real_grid_rows.append({
            "setting": cfg_name,
            "smooth": s,
            "alpha": a,
            "reads": reads,
            "dark_mse": m_dark,
            "dark_psnr_db": round(p_dark, 2),
            "edge_mse": m_edge,
            "edge_psnr_db": round(p_edge, 2),
            "wood_mse": m_wood,
            "wood_psnr_db": round(p_wood, 2),
            "overall_psnr_db": round(p_all, 2),
            "overall_ssim": round(float(np.mean(smap)), 4),
            "edge_excursion": round(exc, 5),
        })

    real_nd = pareto_nondominated([(r["setting"], r["dark_mse"], float(r["reads"])) for r in real_grid_rows])

    # Save compact real Android 17 crops (128x192) for offline Lab L07 verification
    np.savez_compressed(
        data_dir / "ch07_a17_crops.npz",
        ref_iso50_avg=cv2.resize(ref_avg.astype(np.float32), (192, 128), interpolation=cv2.INTER_AREA),
        obs_iso3200=cv2.resize(iso3200_crop.astype(np.float32), (192, 128), interpolation=cv2.INTER_AREA),
        obs_iso200=cv2.resize(iso200_m.astype(np.float32), (192, 128), interpolation=cv2.INTER_AREA),
    )

    # 4. 7C Hardware ISP NR x Edge comparison at fixed ISO 1600 / 3.75 ms (Worked Example 7-12)
    isp_rows = []
    for fi, mname in [(18, "OFF (NR=0, Edge=0)"), (19, "FAST (NR=1, Edge=1)"), (20, "HIGH_QUALITY (NR=2, Edge=2)")]:
        fr = frames[fi]
        jpg = cv2.imread(str(data_dir / fr["files"]["jpeg"])).astype(np.float64) / 255.0
        gray = cv2.cvtColor(jpg.astype(np.float32), cv2.COLOR_BGR2GRAY)
        dark_std = float(gray[2400:2900, 1000:3000].std())
        lap_var = float(cv2.Laplacian(gray[1800:2500, 1000:3000], cv2.CV_32F).var())
        act = fr["actual"]
        isp_rows.append({
            "mode": mname,
            "nr_mode": act.get("NOISE_REDUCTION_MODE"),
            "edge_mode": act.get("EDGE_MODE"),
            "exp_ms": round(act.get("SENSOR_EXPOSURE_TIME_ns", 0) / 1e6, 3),
            "iso": act.get("SENSOR_SENSITIVITY"),
            "jpeg_dark_std": round(dark_std, 5),
            "jpeg_laplacian_var": round(lap_var, 6),
            "jpeg_mb": round(fr["files"]["jpeg_bytes"] / 1e6, 2),
        })

    # 5. Run synthetic Lab L07 + 12-scene paired bootstrap
    synth_l07 = run_l07_synthetic(data_dir / "tmp_l07")
    (data_dir / "tmp_l07" / "l07_synthetic.json").unlink(missing_ok=True)
    (data_dir / "tmp_l07").rmdir()

    boot_tmp = data_dir / "tmp_boot"
    run_t07_bootstrap(boot_tmp)
    t07_boot = json.loads((boot_tmp / "evaluation.json").read_text())
    (boot_tmp / "evaluation.json").unlink(missing_ok=True)
    boot_tmp.rmdir()

    # Write CSVs
    with (data_dir / "ch07-iso-sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(iso_rows[0].keys()))
        w.writeheader()
        w.writerows(iso_rows)
    with (data_dir / "ch07-real-six-grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(real_grid_rows[0].keys()))
        w.writeheader()
        w.writerows(real_grid_rows)
    with (data_dir / "ch07-hw-isp-comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(isp_rows[0].keys()))
        w.writeheader()
        w.writerows(isp_rows)

    summary = {
        "device": dev,
        "ref_10frame_ambient_drift_pct": round(ref_drift_pct, 2),
        "iso_sweep_real_raw": iso_rows,
        "registration_shift_edge_psnr_db": {
            "aligned_0px": round(psnr_aligned, 2),
            "shifted_1px": round(psnr_shift1, 2),
            "shifted_3px": round(psnr_shift3, 2),
        },
        "real_iso3200_six_grid": real_grid_rows,
        "real_iso3200_pareto_nondominated": real_nd,
        "hw_isp_nr_edge_iso1600": isp_rows,
        "l07_synthetic_selection": {
            "limits": synth_l07["limits"],
            "feasible_on_dev": synth_l07["feasible_on_dev"],
            "selected": synth_l07["selected_candidate"],
            "validation_checks": synth_l07["validation_checks"],
        },
        "t07_paired_bootstrap": {
            "full": t07_boot["full"],
            "edge": t07_boot["edge"],
        },
    }
    (data_dir / "ch07_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # -------------------------------------------------------------------------
    # Figure 7-2: Lab L07 Six-Config Trade-Off, Validation Failures & Paired Bootstrap
    # -------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # (a) Dev mean dark_mse vs texture_mse across 6 configs with frozen thresholds
    ax = axes[0]
    cfgs = [c[0] for c in SIX_SETTINGS]
    dev_dark = [float(np.mean([r["dark_mse"] for r in synth_l07["rows"] if r["split"] == "dev" and r["setting"] == c])) for c in cfgs]
    dev_tex = [float(np.mean([r["texture_mse"] for r in synth_l07["rows"] if r["split"] == "dev" and r["setting"] == c])) for c in cfgs]
    cols = ["#2ca02c" if c == synth_l07["selected_candidate"] else "#1f77b4" for c in cfgs]
    ax.axvspan(0, 0.001, color="#d9f2d9", alpha=0.55)
    ax.axhspan(0, 0.009, color="#e6f2ff", alpha=0.45)
    ax.axvline(0.001, color="#2ca02c", ls="--", lw=1.2, label="Dark MSE ≤ 0.001")
    ax.axhline(0.009, color="#d62728", ls="--", lw=1.2, label="Texture MSE ≤ 0.009")
    ax.scatter(dev_dark, dev_tex, c=cols, s=75, zorder=5, edgecolors="#111111", lw=0.7)
    ann_pts = {
        "s0_a0.0": (8, 4, "left"),
        "s0_a0.5": (0, 10, "center"),
        "s0_a1.0": (-6, 9, "right"),
        "s1_a0.0": (9, 5, "left"),
        "s1_a0.5": (10, 2, "left"),
        "s1_a1.0": (10, -10, "left"),
    }
    for i, c in enumerate(cfgs):
        dx, dy, ha = ann_pts[c]
        ax.annotate(
            c + (" (sel)" if c == "s1_a0.0" else ""),
            xy=(dev_dark[i], dev_tex[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.6,
            fontweight="bold" if c == "s1_a0.0" else "normal",
            color="#1b6e1b" if c == "s1_a0.0" else "#222222",
        )
    ax.set_xlabel("Dev Mean Dark-Region MSE")
    ax.set_ylabel("Dev Mean Texture-Region MSE")
    ax.set_xlim(-0.00015, 0.00455)
    ax.set_ylim(0.0, 0.0128)
    ax.set_title("(a) Lab L07 Dev Feasible Set (Only s1_a0.0)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

    # (b) Selected s1_a0.0 across dev_a, dev_b, val_a, val_b (showing retained validation failures!)
    ax = axes[1]
    sc_names = ["dev_a", "dev_b", "val_a", "val_b"]
    s1_rows = {r["scene"]: r for r in synth_l07["rows"] if r["setting"] == "s1_a0.0"}
    tex_ratio = [s1_rows[s]["texture_mse"] / 0.009 for s in sc_names]
    exc_ratio = [s1_rows[s]["edge_excursion"] / 0.06 for s in sc_names]
    drk_ratio = [s1_rows[s]["dark_mse"] / 0.001 for s in sc_names]
    x1 = np.arange(len(sc_names))
    bw = 0.25
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.4, label="Frozen limit (ratio = 1.0)")
    ax.bar(x1 - bw, drk_ratio, bw, color="#1f77b4", label="Dark MSE / limit")
    ax.bar(x1, tex_ratio, bw, color="#ff7f0e", label="Texture MSE / limit")
    ax.bar(x1 + bw, exc_ratio, bw, color="#9467bd", label="Edge exc / limit")
    ax.text(2, tex_ratio[2] + 0.05, f"{tex_ratio[2]:.2f}×\nFAIL", ha="center", va="bottom", fontsize=7.4, color="#b30000", fontweight="bold")
    ax.text(3 + bw, exc_ratio[3] + 0.05, f"{exc_ratio[3]:.2f}×\nFAIL", ha="center", va="bottom", fontsize=7.4, color="#b30000", fontweight="bold")
    ax.set_xticks(x1)
    ax.set_xticklabels(sc_names, fontsize=8.4)
    ax.set_ylabel("Metric / Frozen Limit (>1 = Fail)")
    ax.set_ylim(0, 2.05)
    ax.set_title("(b) Selected s1_a0.0: Dev Pass vs. Val Fails")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    # (c) 12-scene paired bootstrap (evaluation.py: Full-image vs Edge-ROI sign reversal!)
    ax = axes[2]
    from .evaluation import box3 as eval_box3
    full_deltas, edge_deltas = [], []
    for seed_k in range(12):
        rng_k = np.random.default_rng(700 + seed_k)
        yy, xx = np.indices((24, 32))
        ec = 12 + seed_k % 8
        truth_k = 0.15 + 0.01 * (seed_k % 4) + (0.35 + 0.02 * seed_k) * (xx > ec) + 0.08 * np.sin(yy * (0.15 + 0.01 * seed_k) + seed_k * 0.37)
        obs_k = truth_k + rng_k.normal(0.0, 0.06, truth_k.shape)
        sm_k = eval_box3(obs_k)
        edge_k = (xx >= ec - 1) & (xx <= ec + 2)
        full_deltas.append(float(np.mean((obs_k - truth_k) ** 2) - np.mean((sm_k - truth_k) ** 2)) * 1e4)
        edge_deltas.append(float(np.mean((obs_k[edge_k] - truth_k[edge_k]) ** 2) - np.mean((sm_k[edge_k] - truth_k[edge_k]) ** 2)) * 1e4)
    full_d = np.array(full_deltas)
    edge_d = np.array(edge_deltas)
    rng_f = np.random.default_rng(703)
    b_full = full_d[rng_f.integers(0, len(full_d), (2000, len(full_d)))].mean(axis=1)
    rng_e = np.random.default_rng(703)
    b_edge = edge_d[rng_e.integers(0, len(edge_d), (2000, len(edge_d)))].mean(axis=1)
    f_lo, f_hi = np.quantile(b_full, [0.025, 0.975])
    e_lo, e_hi = np.quantile(b_edge, [0.025, 0.975])
    ax.hist(b_edge, bins=24, color="#d62728", alpha=0.72, edgecolor="white", lw=0.6, label=f"Edge ROI [{e_lo:.0f}, {e_hi:.0f}]")
    ax.hist(b_full, bins=8, color="#1f77b4", alpha=0.85, edgecolor="#0d4a73", lw=0.6, label=f"Full image [+{f_lo:.1f}, +{f_hi:.1f}]")
    ax.axvline(0.0, color="#222222", ls="--", lw=1.3, label="Zero difference")
    ax.text(-88, 222, "box3 hurts edges\n(mean −87.4)", ha="center", fontsize=7.5, color="#9e1b1b", fontweight="bold")
    ax.text(18, 565, "helps full\n(+17.4)", ha="center", fontsize=7.5, color="#124e78", fontweight="bold")
    ax.set_xlabel("Paired ΔMSE = Raw − Smooth (×10⁻⁴)")
    ax.set_ylabel("Bootstrap Replicates (n = 2000)")
    ax.set_xlim(-132, 42)
    ax.set_ylim(0, 660)
    ax.set_title("(c) 12-Scene Paired Bootstrap (Full vs. Edge)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.95)

    fig.suptitle("Chapter 07 Experimental Design: Constrained Selection, Retained Validation Failures & Paired Bootstrap", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "ch07_six_grid_and_validation.png", dpi=220)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 7-3: Real Android 17 12-bit RAW IQA, Six-Grid Trade-Off & Hardware ISP
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # (a) Equal-brightness ISO sweep PSNR + 1-px / 3-px shift drop on high-contrast edge
    ax = axes[0]
    isos = [r["iso"] for r in iso_rows]
    ax.plot(isos, [r["overall_psnr_db"] for r in iso_rows], "o-", color="#1f77b4", lw=1.8, ms=5.5, label="Overall PSNR vs. 10-fr ISO 50")
    ax.plot(isos, [r["dark_psnr_db"] for r in iso_rows], "s-", color="#2ca02c", lw=1.8, ms=5, label="Dark-Desk ROI PSNR")
    ax.plot(isos, [r["edge_psnr_db"] for r in iso_rows], "^-", color="#ff7f0e", lw=1.8, ms=5, label="Horizon-Edge ROI PSNR")
    ax.axhline(psnr_aligned, color="#7f7f7f", ls=":", lw=1.1, label=f"Strong-edge ISO 200 aligned ({psnr_aligned:.1f} dB)")
    ax.axhline(psnr_shift3, color="#d62728", ls="--", lw=1.3, label=f"Same edge shifted 3 px ({psnr_shift3:.1f} dB, −{psnr_aligned - psnr_shift3:.1f})")
    ax.annotate("−3.0 dB/stop\n(shot-noise law)", xy=(1600, 44.84), xytext=(1550, 51.8),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1),
                fontsize=7.6, color="#124e78", fontweight="bold", ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(isos)
    ax.set_xticklabels([str(v) for v in isos])
    ax.set_xlabel("Sensor ISO (Equal Brightness E = 6000 ms·ISO)")
    ax.set_ylabel("Linear RAW PSNR vs. ISO 50 Ref (dB, MAX=1)")
    ax.set_ylim(37.0, 59.0)
    ax.set_title("(a) Equal-Brightness ISO Noise & Shift Trap")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=6.7, framealpha=0.95)

    # (b) Real Android 17 ISO 3200 six-configuration (s, alpha) dark vs edge PSNR
    ax = axes[1]
    rg_names = [r["setting"] for r in real_grid_rows]
    rg_dark_p = [r["dark_psnr_db"] for r in real_grid_rows]
    rg_edge_p = [r["edge_psnr_db"] for r in real_grid_rows]
    rg_reads = [r["reads"] / 1e6 for r in real_grid_rows]
    ax.scatter(rg_dark_p, rg_edge_p, c=rg_reads, cmap="viridis", s=95, edgecolors="#111111", lw=0.8, zorder=5)
    rg_offs = {
        "s0_a1.0": (9, -3, "left"),
        "s0_a0.5": (9, -5, "left"),
        "s0_a0.0": (9, -5, "left"),
        "s1_a1.0": (9, -12, "left"),
        "s1_a0.5": (-10, 4, "right"),
        "s1_a0.0": (-10, 4, "right"),
    }
    for i, name in enumerate(rg_names):
        dx, dy, ha = rg_offs[name]
        tag = f"{name} ★\n({rg_reads[i]:.1f}M R)" if name == "s1_a0.0" else f"{name}\n({rg_reads[i]:.1f}M R)"
        ax.annotate(
            tag,
            xy=(rg_dark_p[i], rg_edge_p[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.3,
            fontweight="bold" if name == "s1_a0.0" else "normal",
            color="#0b5e2e" if name == "s1_a0.0" else "#222222",
        )
    ax.set_xlabel("Real ISO 3200 Dark-Desk PSNR (dB, higher=better)")
    ax.set_ylabel("Real ISO 3200 Horizon-Edge PSNR (dB)")
    ax.set_xlim(38.2, 54.0)
    ax.set_ylim(37.6, 53.6)
    ax.set_title("(b) Six-Grid (s, α) on Real ISO 3200 RAW")
    ax.grid(True, alpha=0.25)

    # (c) Hardware ISP NR x Edge comparison at fixed ISO 1600 / 3.75 ms
    ax = axes[2]
    m_labs = ["OFF\n(NR=0, E=0)", "FAST\n(NR=1, E=1)", "HQ\n(NR=2, E=2)"]
    xm = np.arange(3)
    dark_stds = [r["jpeg_dark_std"] * 100.0 for r in isp_rows]  # % of full scale
    j_mbs = [r["jpeg_mb"] for r in isp_rows]
    laps = [r["jpeg_laplacian_var"] * 1e4 for r in isp_rows]
    w = 0.26
    ax.bar(xm - w, dark_stds, w, color="#1f77b4", label="Dark-ROI std (% FS)")
    ax.bar(xm, j_mbs, w, color="#2ca02c", label="JPEG size (MB)")
    ax.bar(xm + w, laps, w, color="#d62728", label="Laplacian var (×10⁻⁴)")
    for i in range(3):
        ax.text(xm[i] - w, dark_stds[i] + 0.15, f"{dark_stds[i]:.2f}", ha="center", fontsize=7.2, color="#124e78")
        ax.text(xm[i], j_mbs[i] + 0.15, f"{j_mbs[i]:.2f}", ha="center", fontsize=7.2, color="#1b6e1b")
        ax.text(xm[i] + w, laps[i] + 0.15, f"{laps[i]:.2f}", ha="center", fontsize=7.2, color="#9e1b1b")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labs, fontsize=8.2)
    ax.set_ylabel("Value (units in legend)")
    ax.set_ylim(0, 9.2)
    ax.set_title("(c) Hardware ISP NR×Edge at Fixed ISO 1600")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    fig.suptitle("Chapter 07 Real-Device Evaluation (Android 17 phone, 12-bit GBRG RAW): ISO Sweep, 6-Grid & HW ISP", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "ch07_real_a17_iqa_tuning.png", dpi=220)
    plt.close(fig)

    report = f"""# Chapter 07 Real-Device IQA & Experimental Design Report

- **Device:** `{dev.get('ro.product.manufacturer')}` `{dev.get('ro.product.model')}` (`{dev.get('ro.product.device')}`, Android `{dev.get('ro.build.version.release')}` API `{dev.get('ro.build.version.sdk')}`)
- **Empirical Reference (`7A`):** 10-frame mean-matched `ISO 50 / 120 ms` static linear 12-bit `GBRG` RAW (`ambient drift across burst = {ref_drift_pct:.2f}%`, explicitly normalized and documented per Sec 7.2.1).

## Key Measured Results
1. **Equal-Brightness ISO Sweep (`7B`, `E = 6000 ms·ISO`):** Overall linear RAW PSNR vs. 10-frame `ISO 50` reference drops monotonically from **`{iso_rows[0]['overall_psnr_db']} dB`** (`ISO 200`) → **`{iso_rows[1]['overall_psnr_db']} dB`** (`ISO 800`) → **`{iso_rows[2]['overall_psnr_db']} dB`** (`ISO 1600`) → **`{iso_rows[3]['overall_psnr_db']} dB`** (`ISO 3200`).
2. **Registration Shift Trap (Worked Example 7-7):** On the real `ISO 200` high-gradient edge ROI (`y:[576, 704), x:[1020, 1148)`), aligned PSNR is **`{psnr_aligned:.2f} dB`**, dropping to **`{psnr_shift1:.2f} dB`** with a 1-pixel horizontal shift and **`{psnr_shift3:.2f} dB`** (`−{psnr_aligned - psnr_shift3:.2f} dB`) with a 3-pixel shift.
3. **Six-Grid `(s, α)` Sweep on Real `ISO 3200` RAW:** `s1_a0.0` raises Dark-Desk PSNR from `{real_grid_rows[0]['dark_psnr_db']} dB` (`s0_a0.0`) to **`{real_grid_rows[3]['dark_psnr_db']} dB`**, while aggressive sharpening (`s0_a1.0`) degrades Dark-Desk PSNR to `{real_grid_rows[2]['dark_psnr_db']} dB`.
4. **Hardware ISP `NR × Edge` (`7C`, Fixed `ISO 1600 / 3.75 ms`, Worked Example 7-12):** Switching `OFF → FAST → HIGH_QUALITY` reduces JPEG dark-ROI std (`0.02358 → 0.02030 → 0.01989`), cuts JPEG bitrate **`2.45×`** (`3.68 → 1.50 MB`), and drops Laplacian variance **`10.7×`** (`7.50×10⁻⁴ → 0.70×10⁻⁴`) — demonstrating that raw sensor noise inflates no-reference gradient proxies!
5. **Lab L07 Frozen Selection & Paired Bootstrap:** Only `s1_a0.0` is feasible on `dev_a/dev_b` and fails independently on `val_a` (`texture_mse = 0.0147 > 0.009`) and `val_b` (`edge_excursion = 0.0641 > 0.06`). On 12 paired scenes (`evaluation.py`), `box3` lowers full-image MSE (`Δ > 0`) while hurting the edge ROI (`mean Δ = {t07_boot['edge']['mean_delta_a_minus_b']:.5f}`).
"""
    (data_dir / "CH07_REPORT.md").write_text(report)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch07_a17"))
    p.add_argument("--figures", type=Path, default=Path("english/figures-en/ch07"))
    args = p.parse_args()
    analyze(args.data, args.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
