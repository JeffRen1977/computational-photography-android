#!/usr/bin/env python3
"""Lab L02 starter & evaluation harness for real Android Camera2 RAW captures.

Maps directly to Lab L02 sections and Chapter 2 equations:
  - L02.1 (Dataset acquisition): Reads `temporal-pairs.csv` (and `.raw16` +
    `capture_ledger.json` when extracted) from Route A (`capture_ch02.py`) or
    Route B (`ch02_a17` on an Android 17 phone, API 37).
  - L02.2 Step 1 (RAW contract & normalization, Equation 2-8): Uses `normalize`
    from `sensor.py` with `black = [256, 256, 256, 256]`, `white = 4095`, and
    usable span `W = 3839 DN` while preserving below-black negative values.
    Compares the three Step 1 frames (dark `002`, normal `008_40ms`, clipped
    `012_120ms_clip`): from the `.raw16` files when extracted, otherwise from the
    committed `frame-statistics.csv`, so the step also runs offline.
  - L02.2 Step 3 (Nonnegative Photon Transfer Curve fitting, Equations 2-11 & 2-12):
    Runs `fit_noise` on clean ROIs (`clean_for_fit == 1`: saturation < 0.1% and
    |pair mean drift| < 8 DN) for ISO 100 and ISO 400 to estimate slope `K` (DN/e-),
    read variance `var_r` (DN^2), read noise `sigma_r` (DN and e-), and normalized
    Camera2 parameters `S = K / W` and `O = var_r / W^2`, printed side by side with
    the HAL `SENSOR_NOISE_PROFILE` (S, O) logged in `capture_ledger.json`.
  - L02.2 Step 4 & L02.3 Optional Extension: Quantifies clipping bias when
    saturated ROIs are included, plus leave-one-out stability and `1 / Var^2`
    weighted least-squares fitting; then prints the same-brightness SNR triad
    (ISO 100/40 ms, 400/10 ms, 1600/2.5 ms) and the N = 1, 2, 4, 8 burst-average
    FPN floor from the committed `ch02_summary.json`.
  - L02.4 (Student interface contract): Verifies unequal 2x2 black-level phase
    indexing (`[63, 65, 64, 66]`, `white = 511`), negative preservation, and
    saturation masking, then shifts the crop right by one column, declares the
    shifted black pattern `[65, 63, 66, 64]`, and asserts that it reproduces the
    matching slice of the unshifted normalization (Section 2.4.5).
  - Optional `--demos`: ten-line illustrations of aliasing (Section 2.1.4,
    Worked example 2-4) and charge- vs. digital-domain binning (Section 2.3.2,
    Worked example 2-6). They are not part of the 2-hour core lab.

Usage:
    python3 english/companion/chapter_02/run_lab_l02.py --data-dir english/data/captures/ch02_a17
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ENG_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ENG_DIR))
from companion.chapter_02.sensor import normalize, fit_noise

# Camera 0 hardware contract for ch02_a17 (12-bit GBRG RAW_SENSOR)
BLACK = 256.0
WHITE = 4095.0
W_SPAN = WHITE - BLACK  # 3839.0 DN usable linear span

# GBRG phase index -> name, and index into Camera2 SENSOR_NOISE_PROFILE (canonical [R, Gr, Gb, B]).
PHASE_NAMES = ["Gb", "B", "R", "Gr"]
HAL_CANONICAL_IDX = {"R": 0, "Gr": 1, "Gb": 2, "B": 3}

# The three Step 1 frames: dark (keep negatives), normal, and clipped highlights.
STEP1_STEMS = [
    ("dark", "002_2B_iso100_0p041ms_dark_f01"),
    ("normal", "008_2B_iso100_40ms_f01"),
    ("clipped", "012_2B_iso100_120ms_clip_f01"),
]


def load_raw16(path: Path, meta: dict) -> np.ndarray:
    """Unpack a row-strided little-endian uint16 buffer into an (H, W) array of DN codes."""
    w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
    buf = np.fromfile(path, dtype=np.uint8)[: h * stride].reshape(h, stride)[:, : w * 2]
    return buf.view("<u2").reshape(h, w)


def part_a_normalization(data_dir: Path) -> None:
    """L02.2 Step 1: compare dark, normal, and clipped frames after Eq (2-8) normalization."""
    ledger_path = data_dir / "capture_ledger.json"
    stats_path = data_dir / "frame-statistics.csv"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {"frames": []}
    by_stem = {f["stem"]: f for f in ledger["frames"]}
    stats = {r["stem"]: r for r in csv.DictReader(stats_path.open())} if stats_path.is_file() else {}

    print("\n[Part A] Step 1 - RAW contract and normalization (dark / normal / clipped)")
    print(f"  {'frame':8s} {'stem':32s} {'source':9s} {'raw mean':>9s} {'norm mean':>10s} {'clip-0 mean':>11s} {'below black':>11s} {'saturated':>9s}")
    for role, stem in STEP1_STEMS:
        raw_path = data_dir / f"{stem}.raw16"
        rec = by_stem.get(stem)
        if raw_path.is_file() and rec is not None:
            raw = load_raw16(raw_path, rec["files"]["raw_meta"])
            norm, valid = normalize(raw, [BLACK] * 4, WHITE)
            clip0 = np.clip(norm, 0.0, None).mean()  # what you get if negatives are clipped before averaging
            print(
                f"  {role:8s} {stem:32s} {'raw16':9s} {raw.mean():9.2f} {norm.mean():+10.5f} {clip0:+11.5f} "
                f"{(raw < BLACK).mean()*100:10.3f}% {(~valid).mean()*100:8.3f}%"
            )
            # GBRG phases in 2x2 order: (0,0)=Gb, (0,1)=B, (1,0)=R, (1,1)=Gr
            ph = [norm[r::2, c::2].mean() for r, c in ((0, 0), (0, 1), (1, 0), (1, 1))]
            print(f"  {'':8s} per-phase signed norm mean: " + "  ".join(f"{n}={v:+.5f}" for n, v in zip(PHASE_NAMES, ph)))
            if role == "dark":
                print(f"  {'':8s} clipping negatives to 0 first raises this mean by {(clip0 / norm.mean() - 1) * 100:.0f}% (Section 2.4.2)")
        elif stem in stats:
            r = stats[stem]
            print(
                f"  {role:8s} {stem:32s} {'csv':9s} {float(r['raw_mean_dn']):9.2f} {float(r['norm_mean']):+10.5f} {'n/a':>11s} "
                f"{float(r['below_black_pct']):10.3f}% {float(r['sat_pct']):8.3f}%"
            )
        else:
            print(f"  {role:8s} {stem:32s} missing (neither .raw16 nor frame-statistics.csv row)")
    if not any((data_dir / f"{stem}.raw16").is_file() for _, stem in STEP1_STEMS):
        print("  (Statistics read from frame-statistics.csv; extract ch02_a17_dataset.tar.gz for the per-phase")
        print("   means and the pixel-level clip-0 comparison.)")


def hal_noise_profile(data_dir: Path, iso: int, phase_name: str):
    """Return the HAL SENSOR_NOISE_PROFILE (S, O) for one ISO and Bayer phase, or None."""
    ledger_path = data_dir / "capture_ledger.json"
    if not ledger_path.is_file():
        return None
    frames = json.loads(ledger_path.read_text())["frames"]
    for f in frames:
        act = f.get("actual", {})
        if act.get("SENSOR_SENSITIVITY") == iso and act.get("SENSOR_NOISE_PROFILE"):
            s, o = act["SENSOR_NOISE_PROFILE"][HAL_CANONICAL_IDX[phase_name]]
            return float(s), float(o)
    return None


def part_c_triad_and_fpn(data_dir: Path) -> None:
    """L02.2 Step 4 (second half): same-brightness SNR triad and burst-average FPN floor."""
    summary_path = data_dir / "ch02_summary.json"
    if not summary_path.is_file():
        print("\n[Part C] ch02_summary.json not found; run analyze_ch02.py to produce it.")
        return
    summary = json.loads(summary_path.read_text())

    triad = summary["same_brightness_triad"]
    base_db = triad[0]["snr_db"]
    print("\n[Part C] Step 4 - Same-brightness SNR triad (white patch, Gb phase)")
    print(f"  {'setting':20s} {'exposure':>9s} {'ISO':>5s} {'mean DN':>8s} {'sigma_t DN':>10s} {'SNR':>6s} {'SNR dB':>7s} {'vs ISO100':>9s}")
    for t in triad:
        print(
            f"  {t['label']:20s} {t['exposure_ms']:7.2f}ms {t['iso']:5d} {t['mean_dn']:8.1f} {t['temporal_std_dn']:10.2f} "
            f"{t['snr_linear']:6.1f} {t['snr_db']:7.2f} {t['snr_db'] - base_db:+8.1f}"
        )
    print("  Expect about -6 dB per 4x ISO step at equal brightness: 4x fewer photoelectrons halve the SNR.")

    burst = summary["fpn_burst_iso400_10ms"]
    print("\n[Part C] Step 4 - Burst averaging and the FPN floor (ISO 400 / 10 ms)")
    print(f"  {'N':>3s} {'spatial var':>12s} {'random var/N':>13s} {'FPN var':>9s} {'sigma_FPN':>10s}")
    for b in burst:
        print(
            f"  {b['N']:3d} {b['spatial_var_detrended_dn2']:10.1f}DN2 {b['temporal_var_over_N_dn2']:11.1f}DN2 "
            f"{b['fpn_var_est_dn2']:7.1f}DN2 {b['fpn_std_est_dn']:8.2f}DN"
        )
    floor = np.mean([b["fpn_var_est_dn2"] for b in burst])
    print(f"  Random part falls as 1/N; the remainder stays near {floor:.1f} DN^2 (sigma_FPN = {np.sqrt(floor):.1f} DN).")
    print("  Averaging more frames cannot push the spatial variance below this fixed-pattern floor (Worked example 2-10).")


def shifted_crop_check() -> None:
    """L02.4: the 2x2 black pattern must move with the crop origin (Section 2.4.5)."""
    sample = np.array([[60, 120, 511, 200], [180, 62, 300, 511]], dtype=float)
    black = [63, 65, 64, 66]  # rows: [63, 65] / [64, 66] at the original origin
    n_u, v_u = normalize(sample, black, 511.0)
    assert n_u[0, 0] < 0 and v_u[0, 0] and not v_u[0, 2]
    print("\n[Contract Check] Unfamiliar black [63,65,64,66] / white 511 / negative & clipped mask: PASSED")

    # Shift the crop window right by one column: the new top-left pixel used to be column 1,
    # so each row of the 2x2 black pattern swaps its two entries -> [65, 63, 66, 64].
    shifted_black = [65, 63, 66, 64]
    n_s, v_s = normalize(sample[:, 1:], shifted_black, 511.0)
    assert np.array_equal(n_s, n_u[:, 1:]) and np.array_equal(v_s, v_u[:, 1:])
    # Reusing the unshifted pattern on the shifted crop must NOT match (the phase pitfall of Section 2.4.5).
    n_wrong, _ = normalize(sample[:, 1:], black, 511.0)
    assert not np.allclose(n_wrong, n_u[:, 1:])
    print("[Contract Check] One-column shifted crop with re-declared black [65,63,66,64] equals the unshifted slice;")
    print("                 reusing [63,65,64,66] on the shifted crop does not: PASSED")


def optional_demos() -> None:
    """Optional demos for Sections 2.1.4 (aliasing) and 2.3.2 (binning); not part of the core lab."""
    n = np.arange(8)
    fast, slow = np.cos(2 * np.pi * 0.75 * n), np.cos(2 * np.pi * 0.25 * n)
    print("\n[Optional Demo] Aliasing (Worked example 2-4): 0.75 cycles/pixel sampled at integer n")
    print(f"  cos(2pi*0.75n) = {np.round(fast, 3).tolist()}")
    print(f"  cos(2pi*0.25n) = {np.round(slow, 3).tolist()}  -> identical samples: {np.allclose(fast, slow)}")

    mu, var_r = 100.0, 25.0  # photoelectrons per pixel, read variance per readout (e-^2)
    single = mu / np.sqrt(mu + var_r)
    charge = 4 * mu / np.sqrt(4 * mu + var_r)        # one readout of the summed charge
    digital = 4 * mu / np.sqrt(4 * mu + 4 * var_r)   # four readouts added afterwards
    print("[Optional Demo] 2x2 binning SNR (Worked example 2-6)")
    print(f"  single={single:.2f}, charge-domain={charge:.2f} ({charge/single:.2f}x), digital-domain={digital:.2f} ({digital/single:.2f}x)")


def leave_one_out_range(means: np.ndarray, variances: np.ndarray) -> dict:
    """Refit PTC leaving each clean ROI out once to gauge parameter sensitivity (L02.3 extension)."""
    ks, vrs = [], []
    for i in range(len(means)):
        mask = np.arange(len(means)) != i
        f = fit_noise(means[mask], variances[mask])
        ks.append(f["shot_dn"])
        vrs.append(f["read_variance_dn2"])
    return {
        "K_min": round(min(ks), 5),
        "K_max": round(max(ks), 5),
        "read_var_min": round(min(vrs), 4),
        "read_var_max": round(max(vrs), 4),
    }


def weighted_linear_fit(means: np.ndarray, variances: np.ndarray) -> dict:
    """Inverse-variance weighted PTC fit (w_i = 1 / max(Var_i, 1.0)^2, L02.3 extension).

    Sample variance uncertainty grows proportionally to Var_i^2 (Section 2.6.5),
    so weighting by 1 / Var_i^2 down-weights noisy high-signal ROIs and anchors
    the read-noise intercept near the dark frames (floored at 1.0 DN^2).
    """
    w = 1.0 / np.maximum(variances, 1.0) ** 2
    W_half = np.diag(np.sqrt(w))
    A = np.column_stack([means, np.ones_like(means)])
    a, b = np.linalg.lstsq(W_half @ A, W_half @ variances, rcond=None)[0]
    a, b = max(0.0, float(a)), max(0.0, float(b))
    # Report unweighted RMSE over all clean points so it is directly comparable to OLS RMSE.
    rmse = float(np.sqrt(np.mean((A @ np.array([a, b]) - variances) ** 2)))
    return {"K_weighted": round(a, 5), "read_var_weighted": round(b, 4), "rmse_dn2": round(rmse, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ENG_DIR / "data" / "captures" / "ch02_a17",
        help="Directory containing ch02_a17 temporal-pairs.csv (and optionally .raw16 files)",
    )
    parser.add_argument("--phase", type=int, default=0, help="GBRG phase index: 0=Gb, 1=B, 2=R, 3=Gr")
    parser.add_argument("--demos", action="store_true", help="Also print the optional aliasing and binning demos")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    pairs_csv = data_dir / "temporal-pairs.csv"
    if not pairs_csv.is_file():
        raise FileNotFoundError(
            f"Missing {pairs_csv}. Capture with capture_ch02.py or download ch02_a17_dataset.tar.gz from Google Drive."
        )

    rows = list(csv.DictReader(pairs_csv.open()))
    print("=== Lab L02 Real-Device RAW Noise Curve Evaluation ===")
    print(f"Dataset: {data_dir} | GBRG black={BLACK}, white={WHITE}, W={W_SPAN} DN | Phase={args.phase} ({PHASE_NAMES[args.phase]})")

    # Part A (L02.2 Step 1): dark / normal / clipped frames, from .raw16 when present, else frame-statistics.csv.
    part_a_normalization(data_dir)

    # Part B (L02.2 Steps 3-4): Unweighted, Clipped-Biased, LOO, and Weighted PTC Fits for ISO 100 and ISO 400.
    # For each ISO and selected Bayer phase (default 0=Gb), temporal-pairs.csv provides 6 ROIs x 6 exposures = 36 rows.
    for iso in (100, 400):
        sub_all = [r for r in rows if int(r["iso"]) == iso and int(r["phase"]) == args.phase]
        # Clean selection: saturation < 0.1% and |pair_mean_difference_dn| < 8 DN (steady illumination).
        sub_clean = [r for r in sub_all if int(r["clean_for_fit"]) == 1]
        ms = np.array([float(r["mean_black_subtracted_dn"]) for r in sub_clean])
        vs = np.array([float(r["pair_noise_variance_dn2"]) for r in sub_clean])
        fit = fit_noise(ms, vs)
        K, vr = fit["shot_dn"], fit["read_variance_dn2"]
        sig_r_dn = np.sqrt(vr)
        # Convert read noise from DN to input-referred electrons via sigma_r(e-) = sigma_r(DN) / K.
        sig_r_e = sig_r_dn / K if K > 0 else 0.0

        # Refit including saturated high-exposure ROIs to measure clipping bias (Step 4).
        ms_all = np.array([float(r["mean_black_subtracted_dn"]) for r in sub_all])
        vs_all = np.array([float(r["pair_noise_variance_dn2"]) for r in sub_all])
        fit_biased = fit_noise(ms_all, vs_all)
        loo = leave_one_out_range(ms, vs)
        wfit = weighted_linear_fit(ms, vs)

        print(f"\n[Part B] ISO {iso} (clean={len(ms)} ROIs, total={len(ms_all)} ROIs):")
        print(f"  Clean unweighted fit : K={K:.5f} DN/e-, var_r={vr:.4f} DN^2 (sigma_r={sig_r_dn:.3f} DN = {sig_r_e:.2f} e-), RMSE={fit['residual_rmse_dn2']:.3f} DN^2")
        # Camera2 SENSOR_NOISE_PROFILE normalization (Eq 2-12): S = K / W, O = var_r / W^2.
        print(f"  Normalized (Eq 2-12) : S={K/W_SPAN:.4e}, O={vr/(W_SPAN**2):.4e}")
        # Step 3: compare with the HAL SENSOR_NOISE_PROFILE pair logged for this ISO and phase.
        hal = hal_noise_profile(data_dir, iso, PHASE_NAMES[args.phase])
        if hal is not None:
            hs, ho = hal
            print(f"  HAL NOISE_PROFILE    : S={hs:.4e}, O={ho:.4e}  (measured/HAL: S x{(K/W_SPAN)/hs:.3f}, O x{(vr/W_SPAN**2)/ho:.1f})")
        print(f"  With clipped points  : K={fit_biased['shot_dn']:.5f} DN/e-, RMSE={fit_biased['residual_rmse_dn2']:.2f} DN^2  <-- clipping bias!")
        print(f"  Grad LOO range       : K in [{loo['K_min']}, {loo['K_max']}], var_r in [{loo['read_var_min']}, {loo['read_var_max']}]")
        print(f"  Grad weighted fit    : K={wfit['K_weighted']:.5f} DN/e-, var_r={wfit['read_var_weighted']:.4f} DN^2")

    # Part C (L02.2 Step 4, second half): same-brightness SNR triad and FPN floor from ch02_summary.json.
    part_c_triad_and_fpn(data_dir)

    # L02.4 contract checks, including the one-column shifted-crop phase test.
    shifted_crop_check()

    if args.demos:
        optional_demos()

if __name__ == "__main__":
    main()
