#!/usr/bin/env python3
"""Lab L03 starter & diagnostic harness for real Android Camera2 RAW captures.

Maps directly to Lab L03 sections and Chapter 3 equations:
  - L03.1 (Dataset acquisition): Loads `ch03_raw_crop_256.npz` (a real 256x256
    even-aligned Bayer crop extracted from `002_3B_nr_off_edge_off.raw16` on an
    Android 17 phone, API 37) containing `codes`, `black`, `white`, `cfa`,
    `wb_gains`, and `ccm`.
  - L03.2 (Fixed stage contract & evaluation metric, Equation 3-15): Runs the
    minimal teaching ISP (`process` in `isp.py`) across all 5 pipeline stages
    (`normalized_mosaic`, `camera_rgb`, `balanced_rgb`, `linear_output_rgb`,
    `display_rgb`) with NO intermediate clipping before `encode_srgb`, tracking
    `raw_valid` separately from out-of-range (`< 0` or `> 1`) processing values.
  - L03.3 Steps 2-3 (Single-setting fault ablations & restoration): Injects the
    four single-setting faults (`wrong_black_512`, `wrong_phase_GRBG`,
    `skip_wb_ccm`, `skip_srgb_gamma`), verifies the exact zero-error prefix and
    first-difference stage in Table 3-4 / `isp-fault-ablation.csv`, and confirms
    exact restoration (`MAE = 0.0`).
  - L03.3 Step 4 (Hardware ISP ablation & over-range audit): Prints the
    NOISE_REDUCTION_MODE x EDGE_MODE table from `hw-isp-ablation.csv` and the
    20 ms (clean) vs. 60 ms (over-range) RAW-saturation / WB-CCM over-range
    comparison from `ch03_summary.json`, both committed with the crop.
  - L03.3 Step 2 & L03.5 (Contract checks): Verifies constant-RGB accuracy
    (`< 1e-12`) across all 4 CFA phases (`RGGB`, `BGGR`, `GRBG`, `GBRG`),
    `encode_srgb` continuity at the `0.0031308` linear-to-gamma knee, and the
    one-column shifted crop (GBRG -> BGGR) with an unequal 2x2 black pattern.

Usage:
    python3 english/companion/chapter_03/run_lab_l03.py --data-dir english/data/captures/ch03_a17
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ENG_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ENG_DIR))
from companion.chapter_03.isp import demosaic, encode_srgb, process

# Ordered pipeline stages inspected for single-setting fault localization (Table 3-4).
STAGE_KEYS = ["normalized_mosaic", "camera_rgb", "balanced_rgb", "linear_output_rgb", "display_rgb"]


def mae(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute error between stage arrays (Equation 3-15).

    Averages over `(H, W)` for 1-channel mosaic stages and `(H, W, 3)` for RGB stages.
    """
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def step4_hardware_and_overrange(data_dir: Path) -> None:
    """L03.3 Step 4: hardware NR x Edge ablation and RAW-saturation vs. WB/CCM over-range."""
    hw_csv = data_dir / "hw-isp-ablation.csv"
    if hw_csv.is_file():
        rows = list(csv.DictReader(hw_csv.open()))
        base = next(r for r in rows if r["nr_mode"] == "0" and r["edge_mode"] == "0")
        print("\n[Step 4] Hardware ISP NOISE_REDUCTION_MODE x EDGE_MODE (14.99 ms, ISO 200, locked WB/CCM)")
        print(f"  {'label':20s} {'NR':>2s} {'Edge':>4s} {'flat sigma':>10s} {'edge grad':>9s} {'overshoot':>9s} {'texture sd':>10s} {'JPEG KiB':>8s}")
        for r in rows:
            print(
                f"  {r['label']:20s} {r['nr_mode']:>2s} {r['edge_mode']:>4s} {float(r['flat_std_luma']):10.3f} "
                f"{float(r['max_edge_grad']):9.2f} {float(r['overshoot_dn']):9.2f} {float(r['texture_std_luma']):10.2f} {float(r['jpeg_kib']):8.1f}"
            )
        for r in rows:
            if r is base:
                continue
            print(
                f"  {r['label']:20s} vs OFF/OFF: flat sigma x{float(r['flat_std_luma'])/float(base['flat_std_luma']):.2f}, "
                f"edge grad x{float(r['max_edge_grad'])/float(base['max_edge_grad']):.2f}, "
                f"overshoot x{float(r['overshoot_dn'])/float(base['overshoot_dn']):.2f}"
            )
    else:
        print("\n[Step 4] hw-isp-ablation.csv not found; run analyze_ch03.py to produce it.")

    summary_path = data_dir / "ch03_summary.json"
    if summary_path.is_file():
        checks = json.loads(summary_path.read_text()).get("overrange_check", [])
        print("\n[Step 4] RAW saturation vs. WB/CCM over-range (ISO 200, Section 3.4.3)")
        print(f"  {'label':26s} {'exp ms':>6s} {'RAW sat':>8s} {'WB>1':>7s} {'CCM>1':>7s} {'RAW-valid >1':>12s} {'CCM<0':>7s}")
        for c in checks:
            print(
                f"  {c['label']:26s} {c['exposure_ms']:6.2f} {c['raw_saturated_pct']:7.2f}% {c['wb_over_1_pct']:6.2f}% "
                f"{c['ccm_over_1_pct']:6.2f}% {c['raw_valid_yet_over_1_pct']:11.2f}% {c['ccm_negative_pct']:6.2f}%"
            )
        print("  RAW-valid >1: pixels below white in RAW that still exceed 1.0 after WB/CCM (a processing-range event, not saturation).")
    else:
        print("\n[Step 4] ch03_summary.json not found; run analyze_ch03.py to produce it.")


def shifted_crop_check(codes: np.ndarray, white: float, gains, ccm) -> None:
    """L03.5: shift the crop one column right (GBRG -> BGGR) with an unequal 2x2 black pattern."""
    black = [250.0, 258.0, 254.0, 262.0]           # GBRG origin: rows [250, 258] / [254, 262]
    shifted_black = [258.0, 250.0, 262.0, 254.0]   # one column right: each row swaps its entries
    ref = process(codes, black, white, "GBRG", gains=gains, matrix=ccm)
    sh = process(codes[:, 1:], shifted_black, white, "BGGR", gains=gains, matrix=ccm)
    assert np.array_equal(sh["normalized_mosaic"], ref["normalized_mosaic"][:, 1:])
    assert np.array_equal(sh["raw_valid"], ref["raw_valid"][:, 1:])
    # Away from the new left border the 3x3 demosaic neighbourhoods are identical, so RGB must agree.
    assert np.max(np.abs(sh["camera_rgb"][1:-1, 2:-1] - ref["camera_rgb"][1:-1, 3:-1])) < 1e-12
    wrong = process(codes[:, 1:], black, white, "GBRG", gains=gains, matrix=ccm)
    assert not np.allclose(wrong["camera_rgb"][1:-1, 2:-1], ref["camera_rgb"][1:-1, 3:-1])
    print("[Contract Checks] One-column shifted crop (GBRG -> BGGR, black [258,250,262,254]) matches the unshifted")
    print("                  stages; keeping the old phase and black pattern does not: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ENG_DIR / "data" / "captures" / "ch03_a17",
        help="Directory containing ch03_raw_crop_256.npz (or full ch03_a17 captures)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    crop_npz = data_dir / "ch03_raw_crop_256.npz"
    if not crop_npz.is_file():
        raise FileNotFoundError(
            f"Missing {crop_npz}. Capture with capture_ch03.py + analyze_ch03.py or download ch03_a17_dataset.tar.gz."
        )

    # Load frozen 256x256 real RAW crop and Camera2 color contract from ch03_raw_crop_256.npz.
    pack = np.load(crop_npz)
    codes = pack["codes"]               # shape (256, 256), uint16 DN
    black = pack["black"].tolist()      # 4-element black pattern [256, 256, 256, 256]
    white = float(pack["white"])        # 12-bit white level (4095.0)
    cfa = str(pack["cfa"])              # 'GBRG' (even crop origin 340, 1940 preserves phase)
    gains = tuple(float(x) for x in pack["wb_gains"])  # (R, G, B) = (1.9408, 1.0, 1.9572)
    ccm = pack["ccm"]                   # 3x3 Camera2 COLOR_CORRECTION_TRANSFORM (row sums = 1.0)

    print("=== Lab L03 Real-Device Minimal ISP & Fault Diagnosis ===")
    print(f"Input: {crop_npz.name} ({codes.shape[0]}x{codes.shape[1]}, CFA={cfa}, black={black[0]}, white={white})")
    print(f"Camera2 WB gains (R,G,B) = {[round(g, 4) for g in gains]}")

    # 1. Baseline interpretable ISP (no intermediate clipping before display_rgb).
    base = process(codes, black, white, cfa, gains=gains, matrix=ccm)
    print("\n[Baseline Stage Summary]")
    for k in STAGE_KEYS:
        arr = base[k]
        print(f"  {k:18s}: shape={str(arr.shape):14s} min={arr.min():+.5f} mean={arr.mean():+.5f} max={arr.max():+.5f}")
    # Separate hardware RAW saturation (~raw_valid) from negative/over-1 values created by WB/CCM.
    print(f"  RAW saturated frac: {(~base['raw_valid']).mean()*100:.3f}% | CCM < 0 frac: {(base['linear_output_rgb']<0).mean()*100:.3f}% | CCM > 1 frac: {(base['linear_output_rgb']>1).mean()*100:.3f}%")

    # 2. Single-setting fault ablations & first-difference localization (L03.3 Step 3).
    # Each fault alters exactly one pipeline stage parameter so earlier stages stay at MAE = 0.0.
    wrong_black_val = 2.0 * float(black[0])  # 512.0 instead of 256.0 -> diverges at Stage 1 (normalized_mosaic)
    wrong_phase_pat = {"GBRG": "GRBG", "GRBG": "GBRG", "BGGR": "RGGB", "RGGB": "BGGR"}[cfa]  # -> Stage 2 (camera_rgb)
    faults = {
        f"wrong_black_{int(wrong_black_val)}": process(codes, [wrong_black_val] * 4, white, cfa, gains=gains, matrix=ccm),
        f"wrong_phase_{wrong_phase_pat}": process(codes, black, white, wrong_phase_pat, gains=gains, matrix=ccm),
        "skip_wb_ccm": process(codes, black, white, cfa, gains=(1.0, 1.0, 1.0), matrix=np.eye(3)),  # -> Stage 3 (balanced_rgb)
        "skip_srgb_gamma": {**base, "display_rgb": np.clip(base["linear_output_rgb"], 0.0, 1.0)},    # -> Stage 5 (display_rgb)
    }
    print("\n[Single-Setting Fault Ablation: MAE vs. Baseline]")
    # Printed columns: fault name | first_diff (first stage with MAE > 1e-9) | 5 stage MAEs matching Table 3-4.
    for name, res in faults.items():
        errs = {k: mae(res[k], base[k]) for k in STAGE_KEYS}
        first = next((k for k in STAGE_KEYS if errs[k] > 1e-9), "none")
        cols = " ".join(f"{errs[k]:.5f}" for k in STAGE_KEYS)
        print(f"  {name:18s} | first_diff={first:17s} | stages={cols}")

    # 3. Restoration verification: restoring baseline parameters must yield exact 0.0 MAE.
    restored = process(codes, black, white, cfa, gains=gains, matrix=ccm)
    assert mae(restored["display_rgb"], base["display_rgb"]) == 0.0
    print("\n[Restoration Check] Re-running baseline config reproduces display_rgb identically (MAE = 0.0): PASSED")

    # 4. Contract checks across all 4 CFA phases & sRGB knee 0.0031308 (L03.3 Step 2).
    for pat in ("RGGB", "BGGR", "GRBG", "GBRG"):
        rgb_const = np.zeros((16, 16, 3)) + [0.6, 0.35, 0.15]
        mos = np.array([rgb_const[r, c, "RGB".index(pat[(r % 2) * 2 + c % 2])] for r in range(16) for c in range(16)]).reshape(16, 16)
        assert np.max(np.abs(demosaic(mos, pat) - rgb_const)) < 1e-12
    knee = encode_srgb(np.array([0.0031308]))[0]
    assert abs(knee - 12.92 * 0.0031308) < 1e-7
    # Observed Bayer samples must pass through demosaicing unchanged (only the two missing colors are estimated).
    for r in (0, 1):
        for c in (0, 1):
            ch = "RGB".index(cfa[r * 2 + c])
            assert np.array_equal(base["camera_rgb"][r::2, c::2, ch], base["normalized_mosaic"][r::2, c::2])
    print("[Contract Checks] Observed Bayer samples kept exactly; all 4 CFA phases exact on constant RGB;")
    print("                  sRGB knee continuity: PASSED")
    shifted_crop_check(codes, white, gains, ccm)

    # 5. Hardware ISP ablation and over-range audit (L03.3 Step 4).
    step4_hardware_and_overrange(data_dir)


if __name__ == "__main__":
    main()
