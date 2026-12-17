#!/usr/bin/env python3
"""Lab L04 real-device Autofocus search & VCM delay diagnosis harness.

Maps directly to Textbook Section 4.8 (Lab L04):
  - L04.1 / L04.2 Steps 1–2: Loads pre-extracted linear RAW (12-bit GBRG Gb
    plane, black=256, white=4095) and hardware-sharpened JPEG sharpness scores
    (Equation 4-2, scaled by 1e4) from `af-sweep.csv` and `vcm-step-response.csv`.
  - L04.2 Step 3 (Dual-Depth & Weak Texture): Compares `full_scan` (14 points)
    against `coarse_to_fine` (10 points) across four ROIs (`crosshair_raw`,
    `near_obj_raw`, `white_raw`, `crosshair_jpeg`) using `separability_ratio =
    (max - min) / max` with threshold `sep_threshold` (default 0.55) to reject
    weak-texture regions (`INSUFFICIENT_EVIDENCE`).
  - L04.2 Step 4 (Settling Gate & VCM Delay): Audits `LENS_STATE` gating
    (`filter_settled_frames`, rejecting 42 `MOVING` frames out of 56 `4B_`
    frames), demonstrates the frame-attribution bug when `f01` `MOVING` frames
    are paired with `requested_diopters`, and prints the F57–F65 step response
    showing the 2-frame optical lag and overshoot settling.
  - L04.3–L04.4: Outputs the peak diopters, parabolic vertices, and states
    evaluated via Equation (4-7).

Works with either:
  - Route A: live captures produced by `python3 english/companion/chapter_04/capture_ch04.py --serial <SERIAL>`
  - Route B: the extracted Google Drive archive `ch04_a17_dataset.tar.gz` (or the lightweight
             `af-sweep.csv` and `vcm-step-response.csv` committed in `english/data/captures/ch04_a17/`)

Usage:
    python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ENG_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ENG_DIR))
from companion.chapter_04.autofocus import (
    coarse_to_fine,
    filter_settled_frames,
    full_scan,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ENG_DIR / "data" / "captures" / "ch04_a17",
        help="Directory containing af-sweep.csv and vcm-step-response.csv",
    )
    parser.add_argument("--sep-threshold", type=float, default=0.55, help="Weak-texture separability threshold")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    sweep_csv = data_dir / "af-sweep.csv"
    trace_csv = data_dir / "vcm-step-response.csv"
    if not sweep_csv.is_file() or not trace_csv.is_file():
        raise FileNotFoundError(f"Missing CSVs in {data_dir}. Run capture_ch04.py + analyze_ch04.py or extract Drive archive.")

    # `af-sweep.csv` contains the 14 settled (LENS_STATE == 0) 4B_ focus positions
    # from 0.00 D (infinity) to 9.49 D (near macro).
    # `vcm-step-response.csv` contains all 65 captured frames (1 Auto-AF + 56 4B_ + 8 4C_).
    settled = list(csv.DictReader(sweep_csv.open()))
    all_rows = list(csv.DictReader(trace_csv.open()))
    # Use returned hardware LENS_FOCUS_DISTANCE (diopters = 1/m) rather than requested command.
    pos = [float(r["actual_diopters"]) for r in settled]

    print("=== Lab L04 Real-Device CDAF Search & Timing Diagnosis (`ch04_a17`) ===")
    print(f"Settled sweep positions: {len(pos)} ({pos[0]:.2f} D -> {pos[-1]:.2f} D)")

    # 1. Compare Full Scan vs. Coarse-to-Fine across 3 real ROIs (dual-depth + weak texture)
    #    plus hardware-sharpened JPEG on the printed chart crosshair.
    #    Scores in the CSV are Equation (4-2) gradient energies on normalized [0, 1] luma/Gb
    #    multiplied by 1e4 for readable display.
    print("\n[1. Dual-Depth & Weak-Texture CDAF Search]")
    for roi, desc in [
        ("crosshair_raw", "Printed chart crosshair (farther plane, RAW)"),
        ("near_obj_raw", "Foreground object on desk (closer plane, RAW)"),
        ("white_raw", "Uniform white patch (weak texture, RAW)"),
        ("crosshair_jpeg", "Printed chart crosshair (HW-sharpened JPEG)"),
    ]:
        sc = [float(r[roi]) for r in settled]
        fs = full_scan(pos, sc, sep_threshold=args.sep_threshold)
        cf = coarse_to_fine(pos, sc, sep_threshold=args.sep_threshold)
        # Printed columns:
        #   obs    = search_observations (distinct sweep indices queried before confirmation)
        #   peak   = discrete diopter with maximum focus score (D)
        #   vertex = 3-point quadratic interpolation peak around best_index (D)
        #   sep    = separability_ratio = (max - min) / max over observed scores
        #   state  = LOCKED if best_score >= min_score and sep >= sep_threshold else INSUFFICIENT_EVIDENCE
        print(f"  {desc}:")
        print(f"    Full scan      : obs={fs['search_observations']:2d} | peak={fs['best_position']:.2f} D | vertex={fs['parabolic_vertex']:.2f} D | sep={fs['separability']:.3f} | state={fs['state']}")
        print(f"    Coarse-to-fine : obs={cf['search_observations']:2d} | peak={cf['best_position']:.2f} D | vertex={cf['parabolic_vertex']:.2f} D | sep={cf['separability']:.3f} | state={cf['state']}")

    # 2. Frame-attribution bug demonstration: using the 1st MOVING frame (f01) of each 4B step as if settled.
    #    Each 4B_ command captures 4 consecutive frames (f01..f04): f01..f03 have LENS_STATE=1 (MOVING)
    #    while only f04 has LENS_STATE=0 (STATIONARY). Because the HAL echoes requested_diopters
    #    immediately in LENS_FOCUS_DISTANCE while the optics lag by 2 frames, pairing f01 with
    #    requested_diopters corrupts the focus curve (crosshair jumps to 0.00 D from stale Auto-AF
    #    optics; near_obj shifts +1.00 D from 5.00 D to 6.00 D).
    b4 = [r for r in all_rows if r["label"].startswith("4B_")]
    unsettled = [r for r in b4 if int(r["lens_state"]) == 1]
    first_moving = [b4[i] for i in range(0, len(b4), 4)]
    bug_cross = full_scan([float(r["requested_diopters"]) for r in first_moving], [float(r["crosshair_raw"]) for r in first_moving], sep_threshold=args.sep_threshold)
    bug_near = full_scan([float(r["requested_diopters"]) for r in first_moving], [float(r["near_obj_raw"]) for r in first_moving], sep_threshold=args.sep_threshold)
    valid_only = filter_settled_frames(b4)
    print("\n[2. Settling Gate & Frame-Attribution Delay Audit]")
    print(f"  Total 4B frames={len(b4)} | Settled (LENS_STATE=0)={len(valid_only)} | Rejected MOVING (LENS_STATE=1)={len(unsettled)}")
    print(f"  Buggy attribution (using f01 MOVING frames) shifts crosshair peak -> {bug_cross['best_position']:.2f} D (vs. true {full_scan(pos, [float(r['crosshair_raw']) for r in settled])['best_position']:.2f} D) and near_obj peak -> {bug_near['best_position']:.2f} D (vs. true {full_scan(pos, [float(r['near_obj_raw']) for r in settled])['best_position']:.2f} D)!")

    # 3. VCM step response (9.49 D -> 3.00 D -> 9.49 D, frames F57..F65).
    #    F57 is the settled start at 9.49 D; F58-F61 command 3.00 D; F62-F65 command 9.50 D.
    #    Printed columns: req (commanded D), act (returned LENS_FOCUS_DISTANCE in D),
    #    LENS_STATE (1=MOVING, 0=STATIONARY), and raw focus scores (x1e4) for both depth planes.
    print("\n[3. Real VCM Step-Response 2-Frame Delay & Settling (F57-F65)]")
    for r in all_rows:
        if int(r["index"]) >= 57:
            print(f"  F{int(r['index']):2d}: req={float(r['requested_diopters']):5.2f}D act={float(r['actual_diopters']):5.2f}D LENS_STATE={r['lens_state']} | crosshair={float(r['crosshair_raw']):.3f} near_obj={float(r['near_obj_raw']):.3f}")


if __name__ == "__main__":
    main()
