#!/usr/bin/env python3
"""Offline & real-device Lab L13 verification runner for Chapter 13.

Verifies all Chapter 13 contracts on the Android 17 phone (API 37) dataset
(13A linear RAW + Wide/Tele optical pair, 13B handheld sub-pixel burst) without
requiring the raw .raw16 / I420 .bin files (129.2 MB .tar.gz archive on Drive,
228.2 MB uncompressed; runs purely on lightweight
CSVs, JSON summaries, and ch13_a17_compact.npz).

Mapping to Chapter 13 sections, equations, and Lab L13 checks:
  - Check 1 (Sec. 13.1.1–13.1.2, 13.2.2, 13.7 / Worked Ex. 13-1, 13-2, 13-3,
    13-7, 13-12, 13-13): Non-uniqueness, sampling phase, constant-0.4 Keys
    bicubic reproduction, 2x2 phase-head assembly order, and 720p->1440p
    RGB float32 memory + MAC budgets.
  - Check 2 (Sec. 13.2.4, 13.4.1–13.4.2, Eq. (13-1)–(13-2)): In-domain 2x SR on
    linear-light green-channel crops (G_norm in [0, 1], zero demosaicing)
    comparing Keys bicubic (a=-0.5), Linear-40 (sr.py), and MLP-228 (learning.py).
  - Check 3 (Sec. 13.1.2, 13.6.1 / Worked Ex. 13-2): Single-factor degradation
    mismatches — wrong sampling phase (1, 1) and no-blur point-sampled aliasing —
    plus unclipped out-of-range overshoot count on flat_hr.
  - Check 4 (Sec. 13.2.4, 13.6.2): Cross-domain transfer between linear RAW
    and ISP sRGB JPEG (jpg_half) on fine fabric texture.
  - Check 5 (Sec. 13.1.4): Simultaneous Wide + Telephoto optical reference
    caveats (focal magnification, exposure ratio, and timestamp skew).
  - Check 6 (Sec. 13.3.1 / Worked Ex. 13-5): 13B handheld burst multi-frame SR
    with 4/4 sub-pixel phase quadrants, comparing point-sampled vs. 3x3
    pre-blurred observations and blind LR vs. oracle HR registration.
  - Check 7 (Sec. 13.5 / Worked Ex. 13-9, 13-10): Video SR quality vs.
    motion-compensated flicker, lookahead latency (0 ms causal vs. 66.7 ms
    centered), and frozen-frame cheat detection (0.000 raw diff, low PSNR).
  - Check 8 (Sec. 13.4.1–13.4.2 / T14 & T15): Deterministic synthetic T14
    (sr.py) 45-row regression and T15 (chapter_14/learning.py) centered
    finite-difference backpropagation verification (< 1e-7).

Usage:
  PYTHONPATH=english python3 -m companion.chapter_13.run_lab_l13 \
      --data-dir english/data/captures/ch13_a17
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

from companion.chapter_13.sr import degrade, patches, targets, assemble, fit_linear, bilinear, experiment as run_t14_experiment
from companion.chapter_14.learning import forward, loss_grad, initialize
from companion.chapter_13.analyze_ch13 import keys_bicubic_2x, interior_metrics


def run_lab(data_dir: Path) -> bool:
    """Execute all 8 Lab L13 checks against data_dir and print a summary table."""
    # Precomputed JSON/CSV ledgers and 160x160 compact test crops from analyze_ch13.py
    summary = json.loads((data_dir / "ch13_summary.json").read_text())
    compact = np.load(data_dir / "ch13_a17_compact.npz")
    si_rows = list(csv.DictReader((data_dir / "ch13_single_image_sr.csv").open()))
    mf_rows = list(csv.DictReader((data_dir / "ch13_multiframe_sr.csv").open()))

    checks: list[tuple[str, bool, str]] = []

    # 1. Analytical Worked Examples (13-1, 13-2, 13-3, 13-7, 13-12, 13-13)
    # Ex. 13-1: Three distinct 4-sample signals produce identical 2-point averages [0.5, 0.5]
    s1 = np.array([0.0, 1.0, 0.0, 1.0])
    s2 = np.array([0.5, 0.5, 0.5, 0.5])
    s3 = np.array([0.2, 0.8, 0.8, 0.2])
    ex1_ok = np.allclose(s1.reshape(2, 2).mean(1), [0.5, 0.5]) and np.allclose(s2.reshape(2, 2).mean(1), [0.5, 0.5]) and np.allclose(s3.reshape(2, 2).mean(1), [0.5, 0.5])
    # Ex. 13-2: Shifting 2-point grouping start index from 0 to 1 changes both values and length
    sig = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    ex2_ok = np.allclose(sig.reshape(3, 2).mean(1), [0.0, 1.0, 0.0]) and np.allclose(sig[1:5].reshape(2, 2).mean(1), [0.5, 0.5])
    # Ex. 13-3: Keys bicubic (a=-0.5) with replicated boundaries must preserve constant 0.4
    ex3_err = float(np.max(np.abs(keys_bicubic_2x(np.full((12, 12), 0.4)) - 0.4)))
    # Ex. 13-7: Phase head outputs are ordered row-major [(0,0), (0,1), (1,0), (1,1)] per LR cell
    ex7_arr = assemble(np.array([[0.1, 0.2, 0.3, 0.4]]), (1, 1))
    ex7_ok = np.allclose(ex7_arr, [[0.1, 0.2], [0.3, 0.4]])
    # Ex. 13-12 & 13-13: 1280x720 -> 2560x1440 RGB float32 payload (MiB) and exact MAC counts
    # Linear-40 counts 9 taps * 4 phases = 36 MACs/LR-px (921,600 * 36 = 33,177,600); 4x adds 16 phases
    cb = summary["compute_budget"]
    ex12_13_ok = (
        abs(cb["input_rgb_f32_mib"] - 10.546875) < 1e-5
        and abs(cb["output_rgb_f32_mib"] - 42.1875) < 1e-5
        and cb["linear40_total_macs"] == 33177600
        and cb["scale4x_linear_total_macs"] == 132710400
    )
    checks.append((
        "1. Analytical contracts (Ex. 13-1/2/3/7/12/13)",
        bool(ex1_ok and ex2_ok and ex3_err < 1e-12 and ex7_ok and ex12_13_ok),
        f"const_err={ex3_err:.1e}, mem={cb['input_rgb_f32_mib']:.2f}->{cb['output_rgb_f32_mib']:.2f} MiB, MACs={cb['linear40_total_macs']:,} (4x={cb['scale4x_linear_total_macs']:,})",
    ))

    # 2. Live single-image 2x SR on real Android 17 linear-RAW test ROIs (matched blur p00)
    # W_lin has shape (10, 4): 9 edge-replicated 3x3 taps + bias 1 -> 4 sub-pixel phases
    # mlp has W1 (10, 16) + W2 (17, 4) = 228 parameters predicting residuals around center tap
    W_lin = compact["W_lin"]
    mlp = {"W1": compact["mlp_W1"], "W2": compact["mlp_W2"]}
    # Ground-truth HR crops are 160x160 linear-light green-channel patches normalized to [0, 1]
    text_hr = compact["text_hr"].astype(np.float64)
    tex_hr = compact["texture_hr"].astype(np.float64)
    flat_hr = compact["flat_hr"].astype(np.float64)

    # Forward degradation: 3x3 uniform box blur + phase (0, 0) 2x decimation -> (80, 80) LR
    lr_t = degrade(text_hr, (0, 0), True)
    lr_x = degrade(tex_hr, (0, 0), True)
    # interior_metrics trims 2 HR border pixels (2:-2, 2:-2) and counts unclipped OOR pixels in [0, 1]
    _, p_bic_t, _ = interior_metrics(keys_bicubic_2x(lr_t), text_hr)
    _, p_lin_t, _ = interior_metrics(assemble(patches(lr_t) @ W_lin, lr_t.shape), text_hr)
    _, p_mlp_t, _ = interior_metrics(assemble(forward(patches(lr_t), mlp)[0], lr_t.shape), text_hr)
    _, p_bic_x, _ = interior_metrics(keys_bicubic_2x(lr_x), tex_hr)
    _, p_lin_x, _ = interior_metrics(assemble(patches(lr_x) @ W_lin, lr_x.shape), tex_hr)
    in_domain_ok = (p_lin_t > p_bic_t + 0.8) and (p_lin_x > p_bic_x + 2.0) and (abs(p_mlp_t - p_lin_t) < 0.3)
    checks.append((
        "2. Real Android 17 Linear-RAW in-domain 2x SR (sr.py & learning.py)",
        in_domain_ok,
        f"text: bic={p_bic_t:.2f} lin40={p_lin_t:.2f} mlp={p_mlp_t:.2f} dB | fabric: bic={p_bic_x:.2f} lin40={p_lin_x:.2f} dB (+{p_lin_x-p_bic_x:.2f})",
    ))

    # 3. Single-factor degradation mismatch (wrong phase p11 & no-blur alias, Ex. 13-2 & Sec. 13.6.1)
    # Wrong phase: 3x3 blur intact, but decimation starts at (1, 1) instead of training phase (0, 0)
    lr_t_p11 = degrade(text_hr, (1, 1), True)
    _, p_near_p11, _ = interior_metrics(np.repeat(np.repeat(lr_t_p11, 2, 0), 2, 1), text_hr)
    _, p_lin_p11, _ = interior_metrics(assemble(patches(lr_t_p11) @ W_lin, lr_t_p11.shape), text_hr)
    # No-blur alias: phase (0, 0) preserved, but 3x3 pre-blur omitted so deblurring weights overshoot
    lr_t_nb = degrade(text_hr, (0, 0), False)
    _, p_bic_nb, _ = interior_metrics(keys_bicubic_2x(lr_t_nb), text_hr)
    _, p_lin_nb, _ = interior_metrics(assemble(patches(lr_t_nb) @ W_lin, lr_t_nb.shape), text_hr)
    lr_f_nb = degrade(flat_hr, (0, 0), False)
    # Count unclipped pixels outside [0, 1] across the full 160x160 flat prediction
    _, _, oor_lin_nb = interior_metrics(assemble(patches(lr_f_nb) @ W_lin, lr_f_nb.shape), flat_hr)
    mismatch_ok = (p_lin_p11 < p_lin_t - 5.0) and (p_lin_p11 < p_near_p11) and (p_lin_nb < p_bic_nb - 3.5) and (oor_lin_nb >= 50)
    checks.append((
        "3. Single-factor phase & blur mismatch + OOR overshoot (Ex. 13-2/Sec. 13.6.1)",
        mismatch_ok,
        f"p11: lin40={p_lin_p11:.2f} (< nearest {p_near_p11:.2f}) | no_blur: lin40={p_lin_nb:.2f} (< bic {p_bic_nb:.2f}), flat OOR={oor_lin_nb}",
    ))

    # 4. Cross-domain Linear-RAW vs ISP sRGB JPEG transfer
    # Compare RAW-fitted W_lin vs. JPEG-fitted W_lin_jpg on 2x-downsampled ISP JPEG luma (jpg_half)
    W_jpg = compact["W_lin_jpg"]
    tex_j = compact["texture_jpg"].astype(np.float64)
    lr_tj = degrade(tex_j, (0, 0), True)
    _, p_bil_j, _ = interior_metrics(bilinear(lr_tj), tex_j)
    _, p_raw_j, _ = interior_metrics(assemble(patches(lr_tj) @ W_lin, lr_tj.shape), tex_j)
    _, p_jpg_j, _ = interior_metrics(assemble(patches(lr_tj) @ W_jpg, lr_tj.shape), tex_j)
    cross_ok = p_jpg_j > p_raw_j > p_bil_j
    checks.append((
        "4. Cross-domain Linear-RAW vs. ISP sRGB JPEG transfer (fine texture)",
        cross_ok,
        f"bilinear={p_bil_j:.2f} < RAW-trained={p_raw_j:.2f} < JPEG-trained={p_jpg_j:.2f} dB",
    ))

    # 5. Simultaneous Wide + Telephoto optical reference caveat (Sec. 13.1.4)
    # Optical pairs from different sensors/lenses introduce magnification, exposure, and sync skew
    wt = summary["wide_tele_13a"]
    wt_ok = wt["optical_mag_ratio"] > 2.5 and wt["exp_ratio"] > 2.5 and wt["timestamp_skew_ms"] > 5.0
    checks.append((
        "5. Optical high-res caveat: simultaneous Wide+Tele exposure & sync skew",
        wt_ok,
        f"mag={wt['optical_mag_ratio']}x, exp={wt['wide_exp_ms']} vs {wt['tele_exp_ms']} ms ({wt['exp_ratio']}x), skew={wt['timestamp_skew_ms']} ms",
    ))

    # 6. 13B Handheld Multi-Frame Sub-Pixel SR (Ex. 13-5 & Transfer)
    # Read CSV rows from 13B_handheld_burst: point-sampled alias allows interleaving across 4/4 quadrants,
    # whereas 3x3 pre-blur caps multi-frame gain (+0.49 dB vs +3.03 dB blind / +5.47 dB oracle at N=4)
    pt_bil = [float(r["blind_psnr_db"]) for r in mf_rows if r["degradation"] == "point_sampled_alias" and r["method"] == "single_bilinear"][0]
    pt_mf4_b = [float(r["blind_psnr_db"]) for r in mf_rows if r["degradation"] == "point_sampled_alias" and r["method"] == "multiframe_splat" and int(r["N_frames"]) == 4][0]
    pt_mf4_o = [float(r["oracle_psnr_db"]) for r in mf_rows if r["degradation"] == "point_sampled_alias" and r["method"] == "multiframe_splat" and int(r["N_frames"]) == 4][0]
    bl_bil = [float(r["blind_psnr_db"]) for r in mf_rows if r["degradation"] == "blurred_box3" and r["method"] == "single_bilinear"][0]
    bl_mf4_b = [float(r["blind_psnr_db"]) for r in mf_rows if r["degradation"] == "blurred_box3" and r["method"] == "multiframe_splat" and int(r["N_frames"]) == 4][0]
    quads = int([r["quadrants"] for r in mf_rows if r["degradation"] == "point_sampled_alias" and int(r["N_frames"]) == 16][0])
    mf_ok = (quads == 4) and (pt_mf4_b > pt_bil + 2.5) and (pt_mf4_o > pt_mf4_b + 1.5) and ((bl_mf4_b - bl_bil) < 1.0)
    checks.append((
        "6. 13B real handheld multi-frame SR & pre-blur transfer (Ex. 13-5)",
        mf_ok,
        f"quads={quads}/4 | point: +{pt_mf4_b-pt_bil:.2f} dB blind / +{pt_mf4_o-pt_bil:.2f} dB oracle | pre-blur: +{bl_mf4_b-bl_bil:.2f} dB",
    ))

    # 7. Video SR temporal consistency & frozen-cheat detection (Ex. 13-9 & 13-10)
    # Audit target-time PSNR alongside motion-compensated flicker RMSE and raw inter-frame difference
    t_by = {r["method"]: r for r in summary["temporal_consistency"]}
    vid_ok = (
        t_by["centered_5f_67ms"]["mean_psnr_db"] > t_by["causal_4f_0ms"]["mean_psnr_db"] > t_by["single_bilinear"]["mean_psnr_db"]
        and t_by["centered_5f_67ms"]["mc_flicker_rmse"] < t_by["single_bilinear"]["mc_flicker_rmse"]
        and t_by["frozen_cheat"]["raw_frame_diff_rmse"] == 0.0
        and t_by["frozen_cheat"]["mean_psnr_db"] < t_by["single_bilinear"]["mean_psnr_db"] - 4.0
    )
    checks.append((
        "7. 13B video SR quality vs. MC flicker, lookahead & frozen cheat (Ex. 13-9/10)",
        vid_ok,
        f"centered(66.7ms)={t_by['centered_5f_67ms']['mean_psnr_db']:.2f}dB (flk={t_by['centered_5f_67ms']['mc_flicker_rmse']:.4f}) > single={t_by['single_bilinear']['mean_psnr_db']:.2f}dB | cheat={t_by['frozen_cheat']['mean_psnr_db']:.2f}dB",
    ))

    # 8. Companion T14 (sr.py) regression + T15 (learning.py) finite-difference gradient check
    # Run T14 deterministic synthetic benchmark (5 test scenes x 3 degradations x 3 methods = 45 rows)
    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / "t14"
        run_t14_experiment(out_p)
        t14 = json.loads((out_p / "sr.json").read_text())
    # Centered finite-difference check on an 8-hidden-unit T15 tanh MLP across W1 & W2 entries
    rng = np.random.default_rng(1313)
    x_fd = rng.normal(size=(8, 10)); x_fd[:, -1] = 1.0  # last column is constant bias 1
    y_fd = rng.normal(size=(8, 4))
    m_fd = initialize(seed=1505, hidden=8)
    _, grads = loss_grad(x_fd, y_fd, m_fd)
    eps = 1e-6
    max_fd_err = 0.0
    for key in ("W1", "W2"):
        for r_i in range(min(3, m_fd[key].shape[0])):
            for c_i in range(min(3, m_fd[key].shape[1])):
                orig = m_fd[key][r_i, c_i]
                m_fd[key][r_i, c_i] = orig + eps
                lp, _ = loss_grad(x_fd, y_fd, m_fd)
                m_fd[key][r_i, c_i] = orig - eps
                lm, _ = loss_grad(x_fd, y_fd, m_fd)
                m_fd[key][r_i, c_i] = orig
                fd = (lp - lm) / (2 * eps)
                max_fd_err = max(max_fd_err, abs(fd - grads[key][r_i, c_i]))
    reg_ok = len(t14["rows"]) == 45 and max_fd_err < 1e-7
    checks.append((
        "8. Companion sr.py T14 regression & learning.py T15 finite-diff backprop",
        reg_ok,
        f"T14 rows={len(t14['rows'])}, max backprop finite-diff err={max_fd_err:.2e}",
    ))

    # Print formatted [PASS]/[FAIL] report; detail line summarizes key metrics for each check
    all_ok = True
    print("\n=== Lab L13 Verification Summary (Android 17 real-device + T14/T15 offline) ===")
    for title, ok, detail in checks:
        tag = "[PASS]" if ok else "[FAIL]"
        all_ok = all_ok and ok
        print(f"  {tag} {title}\n         {detail}")
    print(f"\nOverall Lab L13 status: {'ALL PASS' if all_ok else 'FAILED'} ({sum(1 for _, ok, _ in checks if ok)}/{len(checks)})")
    return all_ok


def run_demos() -> None:
    """Print reproducible Worked Example demos (13-1..13-13) using `sr.py` and `keys_bicubic_2x`."""
    print("\n=== Chapter 13 Worked Example Demos ===")

    # Demo A: WE 13-1 & 13-2 — non-uniqueness & sampling phase
    sigs = [[0.0, 1.0, 0.0, 1.0], [0.5, 0.5, 0.5, 0.5], [0.2, 0.8, 0.8, 0.2]]
    avgs = [np.asarray(s).reshape(2, 2).mean(1).tolist() for s in sigs]
    sig6 = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    print(f"  Demo A (WE 13-1/13-2): all 3 signals average to {avgs[0]} | phase0={sig6.reshape(3,2).mean(1).tolist()} vs phase1={sig6[1:5].reshape(2,2).mean(1).tolist()}")

    # Demo B: WE 13-3 & 13-4 — constant-0.4 Keys bicubic check & smoothness prior selection
    const_err = float(np.max(np.abs(keys_bicubic_2x(np.full((12, 12), 0.4)) - 0.4)))
    print(f"  Demo B (WE 13-3/13-4): Keys bicubic const=0.4 max|err|={const_err:.1e} | (x1-x0)^2: [0.5,0.5]->0.0 vs [0,1]->1.0")

    # Demo C: WE 13-5 & 13-6 — complementary vs. repeated point samples & coverage
    hr4 = np.array([0.1, 0.4, 0.7, 0.2])
    even, odd = hr4[0::2], hr4[1::2]
    interleaved = np.empty_like(hr4)
    interleaved[0::2], interleaved[1::2] = even, odd
    print(f"  Demo C (WE 13-5/13-6): even={even.tolist()} + odd={odd.tolist()} -> {interleaved.tolist()} (exact); 3/4 supported = 75.0% even after fill")

    # Demo D: WE 13-7 & 13-8 — row-major phase write-back & minimum-MSE conditional mean
    block = assemble(np.array([[0.1, 0.2, 0.3, 0.4]]), (1, 1))
    print(f"  Demo D (WE 13-7/13-8): assemble([[0.1,0.2,0.3,0.4]])={block.tolist()} | E[(p-Y)^2]: p=0.5 -> {0.5*0.5**2 + 0.5*0.5**2:.2f} vs p=0/1 -> 0.50")

    # Demo E: WE 13-9..13-13 — lookahead, frozen cheat, local MSE regression, memory & MACs
    lr_px = 1280 * 720
    in_mib = lr_px * 3 * 4 / (1024 ** 2)
    out_mib = (2560 * 1440) * 3 * 4 / (1024 ** 2)
    mac_lin = lr_px * (9 * 4)
    mac_mlp = lr_px * (9 * 16 + 16 * 4)
    mac_4x = lr_px * (9 * 16)
    print(f"  Demo E (WE 13-9..13-13): +-2f @ 30fps={2000/30:.2f} ms | freeze diff=0.0, err=0.2 | mean MSE 0.025->0.029")
    print(f"    720p->1440p RGB f32: {in_mib:.6f}->{out_mib:.4f} MiB (4x) | MACs: lin40={mac_lin:,}, mlp228={mac_mlp:,} ({mac_mlp/mac_lin:.2f}x), 4x_lin={mac_4x:,}")


def main() -> int:
    """CLI entry point accepting --data-dir and returning exit code 0 on all-pass."""
    parser = argparse.ArgumentParser(description="Run offline Lab L13 verification on the Android 17 phone dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("english/data/captures/ch13_a17"))
    parser.add_argument("--demos", action="store_true", help="Print Worked Example 13-1..13-13 demos via sr.py helpers.")
    args = parser.parse_args()
    ok = run_lab(args.data_dir)
    if args.demos:
        run_demos()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
