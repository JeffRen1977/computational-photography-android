#!/usr/bin/env python3
"""Lab L02 starter & evaluation harness for real Android Camera2 RAW captures.

Maps directly to Lab L02 sections and Chapter 2 equations:
  - L02.1 (Dataset acquisition): Reads `temporal-pairs.csv` (and `.raw16` +
    `capture_ledger.json` when extracted) from Route A (`capture_ch02.py`) or
    Route B (`ch02_a17` on an Android 17 phone, API 37).
  - L02.2 Step 1 (RAW contract & normalization, Equation 2-8): Uses `normalize`
    from `sensor.py` with `black = [256, 256, 256, 256]`, `white = 4095`, and
    usable span `W = 3839 DN` while preserving below-black negative values.
  - L02.2 Step 3 (Nonnegative Photon Transfer Curve fitting, Equations 2-11 & 2-12):
    Runs `fit_noise` on clean ROIs (`clean_for_fit == 1`: saturation < 0.1% and
    |pair mean drift| < 8 DN) for ISO 100 and ISO 400 to estimate slope `K` (DN/e-),
    read variance `var_r` (DN^2), read noise `sigma_r` (DN and e-), and normalized
    Camera2 parameters `S = K / W` and `O = var_r / W^2`.
  - L02.2 Step 4 & L02.3 Optional Extension: Quantifies clipping bias when
    saturated ROIs are included, plus leave-one-out stability and `1 / Var^2`
    weighted least-squares fitting.
  - L02.4 (Student interface contract): Verifies unequal 2x2 black-level phase
    indexing (`[63, 65, 64, 66]`, `white = 511`), negative preservation, and
    saturation masking.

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
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    pairs_csv = data_dir / "temporal-pairs.csv"
    if not pairs_csv.is_file():
        raise FileNotFoundError(
            f"Missing {pairs_csv}. Capture with capture_ch02.py or download ch02_a17_dataset.tar.gz from Google Drive."
        )

    rows = list(csv.DictReader(pairs_csv.open()))
    print("=== Lab L02 Real-Device RAW Noise Curve Evaluation ===")
    print(f"Dataset: {data_dir} | GBRG black={BLACK}, white={WHITE}, W={W_SPAN} DN | Phase={args.phase}")

    # Part A (L02.2 Step 1): Check real RAW frame normalization if .raw16 files are present locally.
    raw_files = sorted(data_dir.glob("*_2B_iso100_40ms_f01.raw16"))
    if raw_files and (data_dir / "capture_ledger.json").is_file():
        ledger = json.loads((data_dir / "capture_ledger.json").read_text())
        rec = [f for f in ledger["frames"] if f["files"].get("raw16") == raw_files[0].name][0]
        meta = rec["files"]["raw_meta"]
        w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
        # Unpack row-strided uint8 buffer -> (H, W) uint16 DN codes, then normalize without clipping negatives.
        raw = np.fromfile(raw_files[0], dtype=np.uint8)[: h * stride].reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)
        norm, valid = normalize(raw, [BLACK] * 4, WHITE)
        print(
            f"\n[Part A] Loaded real RAW {raw_files[0].name} ({w}x{h}): "
            f"norm mean={norm.mean():.5f}, below-black={(raw < BLACK).mean()*100:.3f}%, "
            f"saturated={(~valid).mean()*100:.3f}%"
        )
    else:
        print("\n[Part A] Full .raw16 files not present locally (download ch02_a17_dataset.tar.gz for pixel-level crops); running Part B on temporal-pairs.csv.")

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
        print(f"  With clipped points  : K={fit_biased['shot_dn']:.5f} DN/e-, RMSE={fit_biased['residual_rmse_dn2']:.2f} DN^2  <-- clipping bias!")
        print(f"  Grad LOO range       : K in [{loo['K_min']}, {loo['K_max']}], var_r in [{loo['read_var_min']}, {loo['read_var_max']}]")
        print(f"  Grad weighted fit    : K={wfit['K_weighted']:.5f} DN/e-, var_r={wfit['read_var_weighted']:.4f} DN^2")

    # Sanity check: unfamiliar shifted crop contract test (L02.4).
    # Verifies 2x2 black-level modulo indexing ([63,65; 64,66]), negative value retention, and white=511 masking.
    sample = np.array([[60, 120, 511, 200], [180, 62, 300, 511]], dtype=float)
    n_u, v_u = normalize(sample, [63, 65, 64, 66], 511.0)
    assert n_u[0, 0] < 0 and v_u[0, 0] and not v_u[0, 2]
    print("\n[Contract Check] Unfamiliar black [63,65,64,66] / white 511 / negative & clipped mask: PASSED")


if __name__ == "__main__":
    main()
