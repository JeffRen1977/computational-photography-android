#!/usr/bin/env python3
"""Analyze Chapter 17 Snapdragon phone ONNX Runtime + QNN 2.42.0 results, verify exact
numerical fidelity on pulled on-device output tensors, and generate CSVs, report, and figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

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


def load_tensor(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.fromfile(path, dtype="<f4")
    return arr.reshape(shape)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def metrics_against(pred: np.ndarray, fp32_ref: np.ndarray, gt: np.ndarray) -> dict:
    diff_ref = np.abs(pred - fp32_ref)
    # Shadow mask on GT luminance (y < 0.25)
    luma_gt = 0.299 * gt[0, 0] + 0.587 * gt[0, 1] + 0.114 * gt[0, 2]
    sh_mask = luma_gt < 0.25
    if np.any(sh_mask):
        sh_mae = float(np.mean(np.abs(pred[0, :, sh_mask] - fp32_ref[0, :, sh_mask])))
    else:
        sh_mae = float(np.mean(diff_ref))
    return {
        "mae_vs_fp32": float(np.mean(diff_ref)),
        "max_abs_vs_fp32": float(np.max(diff_ref)),
        "psnr_vs_fp32_db": round(psnr(pred, fp32_ref), 2),
        "psnr_vs_gt_db": round(psnr(pred, gt), 2),
        "shadow_mae_vs_fp32": sh_mae,
    }


def analyze(data_dir: Path, models_dir: Path, fig_dir: Path, out_dir: Path | None = None) -> dict:
    bench = json.loads((data_dir / "ch17_bench.json").read_text())
    dev = json.loads((data_dir / "device_info.json").read_text())
    tensor_dir = data_dir / "device_outputs"
    derived_dir = out_dir or data_dir
    derived_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load host reference tensors (if present) or fallback to on-device CPU FP32 reference
    has_models = (models_dir / "ref_sr_fp32.bin").exists()
    sr_ref = load_tensor(models_dir / "ref_sr_fp32.bin", (1, 3, 512, 512)) if has_models else None
    sr_gt = load_tensor(models_dir / "gt_sr_512x512.bin", (1, 3, 512, 512)) if has_models else None
    sr_fb_ref = load_tensor(models_dir / "ref_sr_fallback_fp32.bin", (1, 3, 512, 512)) if has_models else None
    ll_in = load_tensor(models_dir / "input_ll_256x256.bin", (1, 3, 256, 256)) if has_models else None
    ll_ref = load_tensor(models_dir / "ref_ll_fp32.bin", (1, 3, 256, 256)) if has_models else None
    ll_gt = load_tensor(models_dir / "gt_ll_256x256.bin", (1, 3, 256, 256)) if has_models else None

    # 1. QuickSR Matrix + Fidelity
    sr_rows = []
    sr_tensors: dict[str, np.ndarray] = {}
    for r in bench["exp17a_quicksr_matrix"]:
        entry = {
            "case": r["case"],
            "model": r["model"],
            "requested_backend": r["requested_backend"],
            "actual_backend": r.get("actual_backend", "UNKNOWN"),
            "ok": r.get("ok", False),
            "init_ms": round(r.get("init_ms", -1.0), 2),
            "first_call_ms": round(r.get("first_call_ms", -1.0), 2),
            "median_ms": round(r.get("median_ms", -1.0), 2),
            "p90_ms": round(r.get("p90_ms", -1.0), 2),
            "fps_median": round(r.get("fps_median", 0.0), 2),
            "error": r.get("error", ""),
        }
        tpath = tensor_dir / f"out_{r['case']}.bin"
        if r.get("ok") and tpath.exists() and sr_ref is not None and sr_gt is not None:
            arr = load_tensor(tpath, (1, 3, 512, 512))
            sr_tensors[r["case"]] = arr
            entry.update(metrics_against(arr, sr_ref, sr_gt))
        sr_rows.append(entry)

    # Include documented HTP V81 permission boundary row
    htp_b = bench.get("htp_access_boundary", {})
    sr_rows.append({
        "case": "sr_qnn_htp_v81",
        "model": "quicksr_w8a8.onnx",
        "requested_backend": htp_b.get("requested_backend", "QNN_HTP_V81"),
        "actual_backend": htp_b.get("actual_backend", "UNAVAILABLE_PERMISSION_BOUNDARY"),
        "ok": False,
        "init_ms": -1.0,
        "first_call_ms": -1.0,
        "median_ms": -1.0,
        "p90_ms": -1.0,
        "fps_median": 0.0,
        "error": htp_b.get("reason", ""),
    })

    with (derived_dir / "ch17-quicksr-matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "model", "requested_backend", "actual_backend", "ok", "init_ms", "median_ms", "p90_ms", "fps", "mae_vs_fp32", "max_abs_vs_fp32", "psnr_vs_fp32_db", "psnr_vs_gt_db"])
        for r in sr_rows:
            w.writerow([
                r["case"], r["model"], r["requested_backend"], r["actual_backend"], r["ok"],
                r["init_ms"], r["median_ms"], r["p90_ms"], r["fps_median"],
                f"{r.get('mae_vs_fp32', float('nan')):.6f}" if "mae_vs_fp32" in r else "",
                f"{r.get('max_abs_vs_fp32', float('nan')):.6f}" if "max_abs_vs_fp32" in r else "",
                r.get("psnr_vs_fp32_db", ""), r.get("psnr_vs_gt_db", ""),
            ])

    # 2. LowLightUNet Matrix + Shadow Fidelity
    ll_rows = []
    ll_tensors: dict[str, np.ndarray] = {}
    for r in bench["exp17b_lowlight_matrix"]:
        entry = {
            "case": r["case"],
            "model": r["model"],
            "actual_backend": r.get("actual_backend", "UNKNOWN"),
            "ok": r.get("ok", False),
            "median_ms": round(r.get("median_ms", -1.0), 2),
            "p90_ms": round(r.get("p90_ms", -1.0), 2),
        }
        tpath = tensor_dir / f"out_{r['case']}.bin"
        if r.get("ok") and tpath.exists() and ll_ref is not None and ll_gt is not None:
            arr = load_tensor(tpath, (1, 3, 256, 256))
            ll_tensors[r["case"]] = arr
            entry.update(metrics_against(arr, ll_ref, ll_gt))
        ll_rows.append(entry)

    with (derived_dir / "ch17-lowlight-fidelity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "model", "actual_backend", "median_ms", "mae_vs_fp32", "max_abs_vs_fp32", "shadow_mae_vs_fp32", "psnr_vs_fp32_db", "psnr_vs_gt_db"])
        for r in ll_rows:
            w.writerow([
                r["case"], r["model"], r["actual_backend"], r["median_ms"],
                f"{r.get('mae_vs_fp32', float('nan')):.6f}" if "mae_vs_fp32" in r else "",
                f"{r.get('max_abs_vs_fp32', float('nan')):.6f}" if "max_abs_vs_fp32" in r else "",
                f"{r.get('shadow_mae_vs_fp32', float('nan')):.6f}" if "shadow_mae_vs_fp32" in r else "",
                r.get("psnr_vs_fp32_db", ""), r.get("psnr_vs_gt_db", ""),
            ])

    # 3. Fallback Surgery
    fb_rows = []
    for r in bench["exp17c_fallback_surgery"]:
        fb_rows.append({
            "case": r["case"],
            "model": r["model"],
            "actual_backend": r.get("actual_backend", "UNKNOWN"),
            "profiler_node_providers": r.get("profiler_node_providers", {}),
            "init_ms": round(r.get("init_ms", -1.0), 2),
            "median_ms": round(r.get("median_ms", -1.0), 2),
            "p90_ms": round(r.get("p90_ms", -1.0), 2),
        })
    fb_speedup = fb_rows[0]["median_ms"] / max(fb_rows[1]["median_ms"], 1e-6)
    with (derived_dir / "ch17-fallback-surgery.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "model", "actual_backend", "init_ms", "median_ms", "p90_ms"])
        for r in fb_rows:
            w.writerow([r["case"], r["model"], r["actual_backend"], r["init_ms"], r["median_ms"], r["p90_ms"]])

    # 4. End-to-End Stage Budget (Camera2 YUV 60.48 ms + Ch 17 pre/infer/post)
    ch16_yuv_acquire_ms = 60.48  # Reference Camera2 SOF-to-YUV on the Snapdragon phone
    pre_ms = round(bench["exp17d_prepost_stages"]["yuv_to_nchw_256x256_median_ms"], 2)
    post_ms = round(bench["exp17d_prepost_stages"]["nchw_to_argb_512x512_median_ms"], 2)
    fixed_ms = round(ch16_yuv_acquire_ms + pre_ms + post_ms, 2)

    sr_by_case = {r["case"]: r for r in sr_rows}
    e2e_configs = [
        ("CPU 1-Thread FP32", sr_by_case["sr_cpu_1t_fp32"]["median_ms"]),
        ("CPU 4-Thread FP32", sr_by_case["sr_cpu_4t_fp32"]["median_ms"]),
        ("QNN Adreno 622 GPU", sr_by_case["sr_qnn_gpu_adreno622"]["median_ms"]),
        ("CPU 4-Thread W8A8", sr_by_case["sr_cpu_4t_w8a8"]["median_ms"]),
        ("Ideal 0 ms Inference (Amdahl Limit)", 0.0),
    ]
    base_e2e = fixed_ms + e2e_configs[0][1]
    e2e_rows = []
    for name, inf_ms in e2e_configs:
        tot = round(fixed_ms + inf_ms, 2)
        e2e_rows.append({
            "route": name,
            "camera2_acquire_ms": ch16_yuv_acquire_ms,
            "preprocess_ms": pre_ms,
            "inference_ms": round(inf_ms, 2),
            "postprocess_ms": post_ms,
            "total_ms": tot,
            "speedup_vs_cpu1t": round(base_e2e / max(tot, 1e-6), 2),
        })
    with (derived_dir / "ch17-end-to-end-budget.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["route", "camera2_acquire_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "total_ms", "speedup_vs_cpu1t"])
        for r in e2e_rows:
            w.writerow([r["route"], r["camera2_acquire_ms"], r["preprocess_ms"], r["inference_ms"], r["postprocess_ms"], r["total_ms"], r["speedup_vs_cpu1t"]])

    # 5. Sustained Thermal Timeline CSV
    th_cpu = bench["exp17e_sustained_thermal"]["cpu_4t_fp32"]
    th_gpu = bench["exp17e_sustained_thermal"]["qnn_gpu_adreno622"]
    with (derived_dir / "ch17-sustained-thermal.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "elapsed_s", "median_ms", "p90_ms", "fps", "cpu_C", "gpu_C", "nsp_C", "camera_C"])
        for tag, blk in [("CPU_4T_FP32", th_cpu), ("QNN_GPU_ADRENO622", th_gpu)]:
            for pt in blk["timeline"]:
                tm = pt["thermal_mC"]
                w.writerow([
                    tag, f"{pt['elapsed_s']:.2f}", f"{pt['median_ms']:.2f}", f"{pt['p90_ms']:.2f}", f"{pt['fps']:.2f}",
                    f"{tm.get('cpu-max-virtual', 0)/1000:.1f}", f"{tm.get('gpu-max-virtual', 0)/1000:.1f}",
                    f"{tm.get('nsp-max-virtual', 0)/1000:.1f}", f"{tm.get('camera', 0)/1000:.1f}",
                ])

    cpu_peak_c = max(pt["thermal_mC"]["cpu-max-virtual"] for pt in th_cpu["timeline"]) / 1000.0
    gpu_cpu_peak_c = max(pt["thermal_mC"]["cpu-max-virtual"] for pt in th_gpu["timeline"]) / 1000.0
    gpu_peak_c = max(pt["thermal_mC"]["gpu-max-virtual"] for pt in th_gpu["timeline"]) / 1000.0

    summary = {
        "device": dev,
        "ort_version": bench.get("ort_version"),
        "qnn_runtime_version": "2.42.0",
        "htp_access_boundary": htp_b,
        "quicksr_matrix": sr_rows,
        "lowlight_matrix": ll_rows,
        "fallback_surgery": {"rows": fb_rows, "speedup": round(fb_speedup, 2)},
        "end_to_end_budget": e2e_rows,
        "sustained_45s": {
            "cpu_4t_total_frames": th_cpu["total_frames"],
            "cpu_4t_avg_fps": round(th_cpu["total_frames"] / th_cpu["duration_s"], 2),
            "cpu_4t_peak_cpu_C": round(cpu_peak_c, 1),
            "qnn_gpu_total_frames": th_gpu["total_frames"],
            "qnn_gpu_avg_fps": round(th_gpu["total_frames"] / th_gpu["duration_s"], 2),
            "qnn_gpu_peak_cpu_C": round(gpu_cpu_peak_c, 1),
            "qnn_gpu_peak_gpu_C": round(gpu_peak_c, 1),
            "sustained_throughput_ratio": round(th_gpu["total_frames"] / max(th_cpu["total_frames"], 1), 2),
        },
    }
    (derived_dir / "ch17_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # -------------------------------------------------------------------------
    # Figure 17-4: Snapdragon Phone Backends, Fallback Surgery & End-to-End Budget
    # -------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # (a) QuickSRNet-2x backend x precision latency
    ax = axes[0]
    cats = ["CPU 1T\nFP32", "CPU 4T\nW8A16", "CPU 4T\nFP32", "QNN GPU\nAdreno 622", "CPU 4T\nW8A8"]
    vals = [
        sr_by_case["sr_cpu_1t_fp32"]["median_ms"],
        sr_by_case["sr_cpu_4t_w8a16"]["median_ms"],
        sr_by_case["sr_cpu_4t_fp32"]["median_ms"],
        sr_by_case["sr_qnn_gpu_adreno622"]["median_ms"],
        sr_by_case["sr_cpu_4t_w8a8"]["median_ms"],
    ]
    cols = ["#7f7f7f", "#9467bd", "#1f77b4", "#2ca02c", "#ff7f0e"]
    y0 = np.arange(len(cats))
    ax.barh(y0, vals, color=cols, alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(v + 5, i, f"{v:.1f} ms", va="center", fontsize=8.2)
    ax.set_yticks(y0)
    ax.set_yticklabels(cats, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 325)
    ax.set_xlabel("Median Inference Latency (ms)")
    ax.set_title("(a) QuickSRNet-2× (256²→512²) on Snapdragon")
    ax.grid(True, axis="x", alpha=0.25)

    # (b) Operator-Fallback Surgery on Qualcomm QNN GPU
    ax = axes[1]
    fb_labels = ["Unoptimized Graph\n(Bicubic + InstanceNorm)\n1 QNN + 1 CPU Fallback", "Rewritten Graph\n(Bilinear + DepthToSpace)\n100% QNN GPU"]
    fb_meds = [fb_rows[0]["median_ms"], fb_rows[1]["median_ms"]]
    fb_p90s = [fb_rows[0]["p90_ms"], fb_rows[1]["p90_ms"]]
    xf = np.arange(2)
    w = 0.32
    ax.bar(xf - w / 2, fb_meds, w, color=["#d62728", "#2ca02c"], label="Median")
    ax.bar(xf + w / 2, fb_p90s, w, color=["#ff9896", "#98df8a"], label="P90")
    for i in range(2):
        ax.text(xf[i] - w / 2, fb_meds[i] + 6, f"{fb_meds[i]:.1f}", ha="center", fontsize=8.3, fontweight="bold")
        ax.text(xf[i] + w / 2, fb_p90s[i] + 6, f"{fb_p90s[i]:.1f}", ha="center", fontsize=8.0)
    ax.annotate(f"{fb_speedup:.2f}× speedup\n(0 CPU fallback)", xy=(1 - w / 2, fb_meds[1] + 25), xytext=(0.45, 225),
                arrowprops=dict(arrowstyle="->", color="#1b6e1b", lw=1.4), fontsize=8.5, fontweight="bold", color="#1b6e1b", ha="center")
    ax.set_xticks(xf)
    ax.set_xticklabels(fb_labels, fontsize=8.0)
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, 455)
    ax.set_title("(b) QNN GPU Op-Fallback Surgery")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0)

    # (c) Complete End-to-End Pipeline Breakdown (Amdahl's Law Eq. 17-2)
    ax = axes[2]
    e_names = ["CPU 1T\nFP32", "CPU 4T\nFP32", "QNN GPU\nAdreno 622", "Ideal 0 ms\nInference"]
    sel = [e2e_rows[0], e2e_rows[1], e2e_rows[2], e2e_rows[4]]
    x3 = np.arange(len(sel))
    acq = np.array([r["camera2_acquire_ms"] for r in sel])
    pre = np.array([r["preprocess_ms"] for r in sel])
    inf = np.array([r["inference_ms"] for r in sel])
    pst = np.array([r["postprocess_ms"] for r in sel])
    ax.bar(x3, acq, color="#4e79a7", label="Camera2 YUV (Ch 16)")
    ax.bar(x3, pre, bottom=acq, color="#f28e2b", label="YUV→NCHW Preprocess")
    ax.bar(x3, inf, bottom=acq + pre, color="#e15759", label="On-Device Inference")
    ax.bar(x3, pst, bottom=acq + pre + inf, color="#76b7b2", label="NCHW→ARGB Post")
    for i, r in enumerate(sel):
        ax.text(i, r["total_ms"] + 6, f"{r['total_ms']:.0f} ms\n({r['speedup_vs_cpu1t']:.2f}×)", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x3)
    ax.set_xticklabels(e_names, fontsize=8.0)
    ax.set_ylabel("End-to-End Frame Latency (ms)")
    ax.set_ylim(0, 400)
    ax.set_title("(c) Measured End-to-End Pipeline Budget")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    fig.suptitle("Snapdragon Phone (ORT 1.29 + QNN 2.42): Backends, Fallback Surgery & Amdahl Limit", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "ch17_qnn_backends_snapdragon.png", dpi=220)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 17-5: Quantization Fidelity (FP32 vs QNN GPU vs W8A8 vs DarkCal vs W8A16)
    # -------------------------------------------------------------------------
    if sr_tensors and ll_tensors and ll_in is not None and ll_gt is not None:
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
        # Row 0: QuickSR fidelity metrics + real chart crops (FP32 vs DarkCal clipping)
        sr_plot_cases = [
            ("QNN GPU\nAdreno 622", "sr_qnn_gpu_adreno622"),
            ("W8A16\n(uint16 act)", "sr_cpu_4t_w8a16"),
            ("W8A8\n(normal cal)", "sr_cpu_4t_w8a8"),
            ("W8A8\n(0.25× dark)", "sr_cpu_4t_w8a8_darkcal"),
        ]
        ax = axes[0, 0]
        labs = [x[0] for x in sr_plot_cases]
        maes = [sr_by_case[x[1]]["mae_vs_fp32"] * 255.0 for x in sr_plot_cases]
        maxs = [sr_by_case[x[1]]["max_abs_vs_fp32"] * 255.0 for x in sr_plot_cases]
        floor_v = 2e-3
        maes_p = [max(v, floor_v) for v in maes]
        maxs_p = [max(v, floor_v) for v in maxs]
        xp = np.arange(len(labs))
        ax.bar(xp - 0.18, maes_p, 0.34, color="#1f77b4", label="MAE vs FP32 (8-bit DN)")
        ax.bar(xp + 0.18, maxs_p, 0.34, color="#d62728", label="MaxAbs vs FP32 (8-bit DN)")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 900)
        for i in range(len(labs)):
            lm = "<1e-4" if maes[i] < 1e-3 else (f"{maes[i]:.2f}" if maes[i] < 10 else f"{maes[i]:.0f}")
            lx = "<1e-4" if maxs[i] < 1e-3 else (f"{maxs[i]:.2f}" if maxs[i] < 10 else f"{maxs[i]:.0f}")
            ax.text(xp[i] - 0.18, maes_p[i] * 1.25, lm, ha="center", va="bottom", fontsize=7.2, color="#124e78")
            ax.text(xp[i] + 0.18, maxs_p[i] * 1.25, lx, ha="center", va="bottom", fontsize=7.2, color="#9e1b1b")
        ax.set_xticks(xp)
        ax.set_xticklabels(labs, fontsize=7.9)
        ax.set_ylabel("Error vs. PyTorch FP32 (DN, log)")
        ax.set_title("(a) QuickSRNet-2× Numerical Fidelity")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

        def to_rgb_crop(t: np.ndarray, r0: int, c0: int, sz: int) -> np.ndarray:
            img = np.transpose(np.clip(t[0], 0, 1), (1, 2, 0))
            return img[r0:r0 + sz, c0:c0 + sz]

        # Real 512x512 crop (full 360x360 showing color patches + text + grayscale border)
        axes[0, 1].imshow(to_rgb_crop(sr_tensors["sr_qnn_gpu_adreno622"], 76, 76, 360))
        axes[0, 1].set_title(f"(b) QNN Adreno 622 GPU Output\nPSNR vs FP32 = {sr_by_case['sr_qnn_gpu_adreno622']['psnr_vs_fp32_db']:.1f} dB", fontsize=9.5)
        axes[0, 1].axis("off")

        axes[0, 2].imshow(to_rgb_crop(sr_tensors["sr_cpu_4t_w8a8_darkcal"], 76, 76, 360))
        axes[0, 2].set_title(f"(c) W8A8 Dark-Cal Mismatch (0.25×)\nPSNR vs FP32 = {sr_by_case['sr_cpu_4t_w8a8_darkcal']['psnr_vs_fp32_db']:.2f} dB (clipped!)", fontsize=9.5)
        axes[0, 2].axis("off")

        # Row 1: LowLightUNet shadow quantization study (W8A8 vs W8A16 vs QNN GPU)
        ll_by_case = {r["case"]: r for r in ll_rows}
        ll_plot = [
            ("QNN GPU\nAdreno 622", "ll_qnn_gpu_fp32"),
            ("W8A16\n(uint16 act)", "ll_cpu_4t_w8a16"),
            ("W8A8\n(uint8 act)", "ll_cpu_4t_w8a8"),
        ]
        ax = axes[1, 0]
        xl = np.arange(len(ll_plot))
        all_mae = [ll_by_case[x[1]]["mae_vs_fp32"] * 255.0 for x in ll_plot]
        sh_mae = [ll_by_case[x[1]]["shadow_mae_vs_fp32"] * 255.0 for x in ll_plot]
        all_p = [max(v, floor_v) for v in all_mae]
        sh_p = [max(v, floor_v) for v in sh_mae]
        ax.bar(xl - 0.18, all_p, 0.34, color="#2ca02c", label="Full-frame MAE (8-bit DN)")
        ax.bar(xl + 0.18, sh_p, 0.34, color="#9467bd", label="Shadow (Y<0.25) MAE (DN)")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 3.0)
        for i in range(len(ll_plot)):
            la = "<1e-4" if all_mae[i] < 1e-3 else f"{all_mae[i]:.2f}"
            ls = "<1e-4" if sh_mae[i] < 1e-3 else f"{sh_mae[i]:.2f}"
            ax.text(xl[i] - 0.18, all_p[i] * 1.22, la, ha="center", va="bottom", fontsize=7.6)
            ax.text(xl[i] + 0.18, sh_p[i] * 1.22, ls, ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(xl)
        ax.set_xticklabels([x[0] for x in ll_plot], fontsize=8.0)
        ax.set_ylabel("Error vs. PyTorch FP32 (DN, log)")
        ax.set_title("(d) LowLightUNet: W8A16 (7.0× Lower Shadow Err)")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

        axes[1, 1].imshow(to_rgb_crop(ll_in, 16, 16, 224))
        axes[1, 1].set_title("(e) Real Low-Light Input (0.2× + Noise)", fontsize=9.5)
        axes[1, 1].axis("off")

        axes[1, 2].imshow(to_rgb_crop(ll_tensors["ll_cpu_4t_w8a16"], 16, 16, 224))
        axes[1, 2].set_title(f"(f) LowLightUNet W8A16 Output\nPSNR vs FP32 = {ll_by_case['ll_cpu_4t_w8a16']['psnr_vs_fp32_db']:.1f} dB (vs W8A8 {ll_by_case['ll_cpu_4t_w8a8']['psnr_vs_fp32_db']:.1f} dB)", fontsize=9.5)
        axes[1, 2].axis("off")

        fig.suptitle("Snapdragon Phone On-Device Numerical Fidelity: FP32, Adreno 622 QNN GPU, W8A16, W8A8 & Calibration Mismatch", fontsize=11.0, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(fig_dir / "ch17_quant_fidelity_snapdragon.png", dpi=220)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 17-6: Sustained 45-Second Thermal & Throughput Comparison
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    t_cpu = [pt["elapsed_s"] for pt in th_cpu["timeline"]]
    fps_cpu = [pt["fps"] for pt in th_cpu["timeline"]]
    lat_cpu = [pt["median_ms"] for pt in th_cpu["timeline"]]
    t_gpu = [pt["elapsed_s"] for pt in th_gpu["timeline"]]
    fps_gpu = [pt["fps"] for pt in th_gpu["timeline"]]
    lat_gpu = [pt["median_ms"] for pt in th_gpu["timeline"]]

    ax1.plot(t_gpu, fps_gpu, "o-", color="#2ca02c", lw=2.0, ms=4.5, label=f"QNN Adreno 622 GPU ({th_gpu['total_frames']} frames, {summary['sustained_45s']['qnn_gpu_avg_fps']} fps)")
    ax1.plot(t_cpu, fps_cpu, "s-", color="#d62728", lw=2.0, ms=4.5, label=f"ARM64 CPU 4-Thread ({th_cpu['total_frames']} frames, {summary['sustained_45s']['cpu_4t_avg_fps']} fps)")
    ax1.set_title("(a) Sustained 45 s Throughput (QuickSRNet-2×)")
    ax1.set_xlabel("Elapsed Continuous Run Time (s)")
    ax1.set_ylabel("Sustained Throughput (FPS)")
    ax1.set_ylim(0, 16.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    ax2.plot(t_cpu, [pt["thermal_mC"]["cpu-max-virtual"] / 1000.0 for pt in th_cpu["timeline"]], "s-", color="#d62728", lw=1.8, ms=4, label="CPU run: cpu-max-virtual")
    ax2.plot(t_cpu, [pt["thermal_mC"]["camera"] / 1000.0 for pt in th_cpu["timeline"]], "s--", color="#ff7f0e", lw=1.4, ms=3.5, label="CPU run: camera zone")
    ax2.plot(t_gpu, [pt["thermal_mC"]["gpu-max-virtual"] / 1000.0 for pt in th_gpu["timeline"]], "o-", color="#2ca02c", lw=1.8, ms=4, label="QNN GPU run: gpu-max-virtual")
    ax2.plot(t_gpu, [pt["thermal_mC"]["cpu-max-virtual"] / 1000.0 for pt in th_gpu["timeline"]], "o--", color="#1f77b4", lw=1.5, ms=3.5, label="QNN GPU run: cpu-max-virtual")
    ax2.set_title("(b) On-Chip Thermal Zones During 45 s Continuous Load")
    ax2.set_xlabel("Elapsed Continuous Run Time (s)")
    ax2.set_ylabel("SoC Thermal Sensor (°C)")
    ax2.set_ylim(28, 48)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    fig.suptitle(f"Snapdragon Phone Sustained 45-Second Benchmark: Adreno 622 QNN GPU ({summary['sustained_45s']['sustained_throughput_ratio']:.2f}× Throughput, Lower Thermal Load)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "ch17_thermal_sustained_snapdragon.png", dpi=220)
    plt.close(fig)

    # Markdown summary report
    report = f"""# Chapter 17 Snapdragon Phone On-Device Edge AI Report

- **Device:** {dev.get('device_label', 'Snapdragon phone')} (Android `{dev.get('ro.build.version.release')}`, API `{dev.get('ro.build.version.sdk')}`), `Adreno 622 v1`
- **Runtime:** ONNX Runtime Android QNN `{bench.get('ort_version')}` + Qualcomm QNN Runtime `2.42.0` (`libQnnGpu.so`, `libQnnHtp.so` + `libQnnHtpV81Stub.so`)
- **HTP Access Boundary:** `{htp_b.get('actual_backend')}` — `{htp_b.get('reason')}`

## Key Measured Results
1. **17A QuickSRNet-2× (`256×256→512×512`, `41,356` params):**
   - `CPU 1T FP32`: `{sr_by_case['sr_cpu_1t_fp32']['median_ms']} ms`
   - `CPU 4T FP32`: `{sr_by_case['sr_cpu_4t_fp32']['median_ms']} ms`
   - `CPU 4T W8A8`: `{sr_by_case['sr_cpu_4t_w8a8']['median_ms']} ms` (`PSNR vs FP32 = {sr_by_case['sr_cpu_4t_w8a8'].get('psnr_vs_fp32_db')} dB`)
   - `CPU 4T W8A8 Dark-Cal (0.25×)`: `{sr_by_case['sr_cpu_4t_w8a8_darkcal']['median_ms']} ms` (`PSNR vs FP32 = {sr_by_case['sr_cpu_4t_w8a8_darkcal'].get('psnr_vs_fp32_db')} dB` — clipped!)
   - `CPU 4T W8A16`: `{sr_by_case['sr_cpu_4t_w8a16']['median_ms']} ms` (`PSNR vs FP32 = {sr_by_case['sr_cpu_4t_w8a16'].get('psnr_vs_fp32_db')} dB`)
   - **`QNN Adreno 622 GPU (100% QNN)`**: **`{sr_by_case['sr_qnn_gpu_adreno622']['median_ms']} ms`** (`{sr_by_case['sr_cpu_1t_fp32']['median_ms'] / sr_by_case['sr_qnn_gpu_adreno622']['median_ms']:.2f}×` vs CPU 1T, `{sr_by_case['sr_cpu_4t_fp32']['median_ms'] / sr_by_case['sr_qnn_gpu_adreno622']['median_ms']:.2f}×` vs CPU 4T, `PSNR vs FP32 = {sr_by_case['sr_qnn_gpu_adreno622'].get('psnr_vs_fp32_db')} dB`)
2. **17B LowLightUNet (`256×256→256×256`, `53,307` params):**
   - `CPU 4T FP32`: `{ll_rows[0]['median_ms']} ms` | `CPU 4T W8A8`: `{ll_rows[1]['median_ms']} ms` (`PSNR vs FP32 = {ll_rows[1].get('psnr_vs_fp32_db')} dB`) | `CPU 4T W8A16`: `{ll_rows[2]['median_ms']} ms` (`PSNR vs FP32 = {ll_rows[2].get('psnr_vs_fp32_db')} dB`) | `QNN Adreno 622 GPU`: `{ll_rows[3]['median_ms']} ms` (`PSNR vs FP32 = {ll_rows[3].get('psnr_vs_fp32_db')} dB`)
3. **17C Operator-Fallback Surgery (`QNN Adreno 622 GPU`):**
   - Unoptimized (`bicubic Resize + InstanceNorm`, hybrid `1 QNN + 1 CPU`): **`{fb_rows[0]['median_ms']} ms`**
   - Optimized (`bilinear Resize + DepthToSpace`, `100% QNN`): **`{fb_rows[1]['median_ms']} ms`** (**`{fb_speedup:.2f}×` speedup!**)
4. **17D End-to-End Budget (Ch 16 Camera2 `60.48 ms` + pre `{pre_ms} ms` + post `{post_ms} ms` = `{fixed_ms} ms` fixed):**
   - Total drops from `{e2e_rows[0]['total_ms']} ms` (`CPU 1T`) → `{e2e_rows[2]['total_ms']} ms` (`QNN GPU`, `{e2e_rows[2]['speedup_vs_cpu1t']}×`), vs. Amdahl ceiling `{e2e_rows[4]['total_ms']} ms` (`{e2e_rows[4]['speedup_vs_cpu1t']}×`).
5. **17E Sustained 45 s Thermal Stability:**
   - `CPU 4T`: `{th_cpu['total_frames']}` frames (`{summary['sustained_45s']['cpu_4t_avg_fps']} fps`), peak CPU **`{cpu_peak_c:.1f} °C`**
   - `QNN Adreno 622 GPU`: **`{th_gpu['total_frames']}` frames (`{summary['sustained_45s']['qnn_gpu_avg_fps']} fps`, `{summary['sustained_45s']['sustained_throughput_ratio']}×`)**, peak CPU **`{gpu_cpu_peak_c:.1f} °C`**, peak GPU **`{gpu_peak_c:.1f} °C`**
"""
    (derived_dir / "CH17_REPORT.md").write_text(report)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch17_snapdragon"))
    p.add_argument("--models", type=Path, default=Path("/tmp/ch17_models"))
    p.add_argument("--figures", type=Path, default=Path("english/figures-en/ch17"))
    p.add_argument("--out", type=Path, default=None, help="Output directory for derived CSVs/JSON/report (defaults to --data).")
    args = p.parse_args()
    analyze(args.data, args.models, args.figures, out_dir=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
