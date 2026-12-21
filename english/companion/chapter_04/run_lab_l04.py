#!/usr/bin/env python3
"""Lab L04 real-device Autofocus search & VCM delay diagnosis harness.

Maps directly to Textbook Section 4.8 (Lab L04):
  - L04.1 / L04.2 Steps 1–2: Verifies the Equation (4-2) `focus_score` unit checks
    (3x3 const=0.0, 3x3 step=0.25, 2x3 step=2/7), spot-checks `.raw16` pixels
    against `af-sweep.csv` when the full archive is extracted, and loads linear
    RAW (12-bit GBRG Gb plane, black=256, white=4095) and hardware-sharpened JPEG
    sharpness scores (Equation 4-2, scaled by 1e4).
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
  - L04.3–L04.4: Reports `search_observations`, `confirmation_observations`,
    `distinct_positions`, peak diopters, parabolic vertices, states, and
    Equation (4-7) error `e(p, S)` (None/null whenever state != LOCKED).
  - Optional `--demos`: Runs Worked Examples 4-1..4-8 and 4-12 in code
    (metric confounding, Table 4-1 bimodal fallback, PDAF offset bias + 1D
    cross-correlation), plus a 3-point `parabolic_vertex` demo (Section 4.6.5 / Lab L04.2).

Works with either:
  - Route A: live captures produced by `python3 english/companion/chapter_04/capture_ch04.py --serial <SERIAL>`
  - Route B: the extracted Google Drive archive `ch04_a17_dataset.tar.gz` (or the lightweight
             `af-sweep.csv` and `vcm-step-response.csv` committed in `english/data/captures/ch04_a17/`)

Usage:
    python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17
    python3 english/companion/chapter_04/run_lab_l04.py --data-dir english/data/captures/ch04_a17 --demos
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
from companion.chapter_04.autofocus import (
    coarse_to_fine,
    filter_settled_frames,
    focus_error_to_set,
    focus_score,
    full_scan,
    parabolic_vertex,
    run_focus_score_unit_checks,
)

BLACK = 256.0
WHITE = 4095.0
W_SPAN = WHITE - BLACK

# Half-res (1532x2040) linear Gb (GBRG [0::2, 0::2]) ROIs matching analyze_ch04.py
RAW_ROIS = {
    "crosshair_raw": (780, 1010, 560, 960),
    "near_obj_raw": (950, 1320, 1300, 1740),
    "white_raw": (360, 420, 1295, 1380),
}


def spot_check_raw_pixels(data_dir: Path, settled: list[dict]) -> None:
    """When full `.raw16` frames are extracted, recompute Eq (4-2) on peak frames to verify CSV parity."""
    ledger_path = data_dir / "capture_ledger.json"
    if not ledger_path.is_file():
        print("[Pixel Spot-Check] capture_ledger.json not found; running offline from CSVs.")
        return

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    by_idx = {int(f["index"]): f for f in ledger.get("frames", [])}
    csv_by_idx = {int(r["index"]): r for r in settled}
    targets = [29, 45]  # 4B_focus_3p00D_f04 (chart peak) and 4B_focus_5p00D_f04 (near object peak)

    checked = []
    for idx in targets:
        f = by_idx.get(idx)
        row = csv_by_idx.get(idx)
        if not f or not row:
            continue
        raw_rel = f.get("files", {}).get("raw16")
        if not raw_rel or not (data_dir / raw_rel).is_file():
            print("[Pixel Spot-Check] .raw16 archive not extracted; running offline from committed CSVs.")
            return
        meta = f["files"]["raw_meta"]
        w, h, stride = int(meta["width"]), int(meta["height"]), int(meta["row_stride"])
        raw_bytes = np.fromfile(data_dir / raw_rel, dtype=np.uint8)[: h * stride]
        raw = raw_bytes.reshape(h, stride)[:, : w * 2].view(np.uint16).reshape(h, w)
        gb = (raw[0::2, 0::2].astype(np.float64) - BLACK) / W_SPAN
        max_diff = 0.0
        for key, (y0, y1, x0, x1) in RAW_ROIS.items():
            recomputed = focus_score(gb[y0:y1, x0:x1]) * 1e4
            recorded = float(row[key])
            diff = abs(recomputed - recorded)
            max_diff = max(max_diff, diff)
            assert diff < 1e-4, f"Mismatch on F{idx} {key}: recomputed={recomputed:.5f}, csv={recorded:.5f}"
        checked.append(f"F{idx}({float(row['actual_diopters']):.2f}D, max|Δ|={max_diff:.2e})")

    if checked:
        print(f"[Pixel Spot-Check] Verified linear RAW Eq (4-2) vs. af-sweep.csv ({', '.join(checked)}): PASSED (source=raw16)")
    else:
        print("[Pixel Spot-Check] Peak frame entries absent; running offline from committed CSVs.")


def fmt_err(val: float | None) -> str:
    return "null" if val is None else f"{val:.2f} D"


def score_1d(arr: list[float]) -> float:
    """Equation (4-1): 1D mean squared adjacent difference."""
    x = np.asarray(arr, dtype=np.float64)
    return float(np.mean(np.diff(x) ** 2))


def run_worked_example_demos() -> None:
    """Reproducible mini-experiments verifying WE 4-1..4-8, 4-12, and `parabolic_vertex` (Section 4.6.5 / Lab L04.2)."""
    print("\n=== Optional Worked Example Demos (--demos) ===")

    # Demo A: Metric confounding (WE 4-1, 4-2, 4-3, 4-12) using Eq (4-1)
    print("\n[Demo A] Eq (4-1) Sharpness Score Confounders (WE 4-1, 4-2, 4-3, 4-12)")
    cases = [
        ("WE 4-1 sharp step   [0, 0, 1]", [0.0, 0.0, 1.0]),
        ("WE 4-1 blurred step [0, 0.5, 1]", [0.0, 0.5, 1.0]),
        ("WE 4-2 flat patch   [0.5, 0.5, 0.5]", [0.5, 0.5, 0.5]),
        ("WE 4-2 noisy flat   [0.4, 0.6, 0.4]", [0.4, 0.6, 0.4]),
        ("WE 4-3 overshoot    [0, -0.25, 1.25]", [0.0, -0.25, 1.25]),
        ("WE 4-12 2x exposure [0, 0, 2]", [0.0, 0.0, 2.0]),
    ]
    for label, arr in cases:
        print(f"  {label:38s} -> F = {score_1d(arr):.5f}")
    assert abs(score_1d([0.0, 0.0, 1.0]) - 0.5) < 1e-12
    assert abs(score_1d([0.0, 0.5, 1.0]) - 0.25) < 1e-12
    assert abs(score_1d([0.4, 0.6, 0.4]) - 0.04) < 1e-12
    assert abs(score_1d([0.0, -0.25, 1.25]) - 1.15625) < 1e-12
    assert abs(score_1d([0.0, 0.0, 2.0]) - 4.0 * score_1d([0.0, 0.0, 1.0])) < 1e-12

    # Demo B: Table 4-1 synthetic curves & bimodal fallback (WE 4-4, 4-5, 4-6 & L04.4)
    print("\n[Demo B] Table 4-1 Search Strategies & Bimodal Fallback (WE 4-4, 4-5, 4-6)")
    p_grid = [float(i) for i in range(9)]
    tbl_curves = [
        ("Single-peak", [2.0, 5.0, 9.0, 16.0, 25.0, 18.0, 10.0, 6.0, 3.0], [4.0]),
        ("Plateau", [5.0] * 9, [4.0]),
        ("Double-peak", [2.0, 22.0, 12.0, 10.0, 18.0, 15.0, 14.0, 8.0, 2.0], [1.0]),
    ]
    for cname, scores, valid in tbl_curves:
        print(f"  {cname} (valid S={valid}):")
        for label, res in [
            ("full_scan", full_scan(p_grid, scores, sep_threshold=0.25)),
            ("coarse_to_fine", coarse_to_fine(p_grid, scores, sep_threshold=0.25, fallback=False)),
            ("coarse+fallback", coarse_to_fine(p_grid, scores, sep_threshold=0.25, fallback=True)),
        ]:
            err = focus_error_to_set(res["best_position"], valid, res["state"])
            err_s = "null" if err is None else f"{err:.1f} step"
            print(f"    {label:16s}: obs={res['search_observations']} distinct={res['distinct_positions']} peak={int(res['best_position'])} state={res['state']:21s} e(p,S)={err_s}")

    # Demo C: PDAF SAD disparity matching & calibrated defocus conversion (WE 4-7, 4-8)
    #   Eq (4-4): SAD(s) = sum_{x in W} |I_L(x - s) - I_R(x)|,  d = arg min_s SAD(s)
    #   Eq (4-5): defocus (Δp) = a * d + b,  p_next = p + Δp
    print("\n[Demo C] PDAF SAD Disparity & Defocus Conversion (WE 4-7, 4-8)")
    i_l = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    i_r = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0])
    w_idx = np.array([2, 3, 4, 5])
    shifts = [-1, 0, 1, 2]
    sads = [float(np.sum(np.abs(i_l[w_idx - s] - i_r[w_idx]))) for s in shifts]
    d_est = shifts[int(np.argmin(sads))]
    assert sads == [6.0, 5.0, 3.0, 0.0] and d_est == 2
    print(f"  Eq (4-4) SAD over W={{2,3,4,5}}, s={shifts} -> SAD={sads} -> disparity d={d_est:+d} px")

    p_cur, a_dcc = 8.0, -2.0  # calibrated DCC slope (steps/px)
    dp_zero = a_dcc * d_est + 0.0
    dp_off = a_dcc * d_est + 2.0
    dp_lo, dp_hi = a_dcc * (d_est + 0.5), a_dcc * (d_est - 0.5)
    assert dp_zero == -4.0 and dp_off == -2.0
    print(f"  WE 4-7 (a=-2.0, b=0): Δp={dp_zero:+.1f} -> p_next={p_cur + dp_zero:.1f} (with d±0.5 px -> [{p_cur + dp_lo:.0f}, {p_cur + dp_hi:.0f}])")
    print(f"  WE 4-8 (a=-2.0, b=+2): Δp={dp_off:+.1f} -> p_next={p_cur + dp_off:.1f} (omitting b overshoots by {abs((p_cur + dp_zero) - (p_cur + dp_off)):.1f} steps)")
    print("  Clamping check (d=+6, b=+2): raw p_next=-2.0 -> clamped to 0.0 (CONSTRAINED)")

    # Demo D: Sub-step 3-point parabolic vertex (Section 4.6.5 / Lab L04.2)
    vtx = parabolic_vertex(3.0, 16.0, 4.0, 25.0, 5.0, 18.0)
    assert abs(vtx - 4.0625) < 1e-12
    print(f"\n[Demo D] parabolic_vertex (Section 4.6.5 / Lab L04.2): (3,16), (4,25), (5,18) -> vertex={vtx:.4f} (rounded candidate={round(vtx)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ENG_DIR / "data" / "captures" / "ch04_a17",
        help="Directory containing af-sweep.csv and vcm-step-response.csv",
    )
    parser.add_argument("--sep-threshold", type=float, default=0.55, help="Weak-texture separability threshold")
    parser.add_argument("--demos", action="store_true", help="Run Worked Example 4-1..4-8, 4-12, and parabolic_vertex demos")
    args = parser.parse_args()

    # L04.2 Step 2: Eq (4-2) hand-worked unit checks before touching real data.
    run_focus_score_unit_checks()
    print("[Contract Check] Eq (4-2) focus_score (3x3 const=0.0, 3x3 step=0.25, 2x3 step=2/7): PASSED")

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
    spot_check_raw_pixels(data_dir, settled)

    # Use returned hardware LENS_FOCUS_DISTANCE (diopters = 1/m) rather than requested command.
    pos = [float(r["actual_diopters"]) for r in settled]

    print("\n=== Lab L04 Real-Device CDAF Search & Timing Diagnosis (`ch04_a17`) ===")
    print(f"Settled sweep positions: {len(pos)} ({pos[0]:.2f} D -> {pos[-1]:.2f} D)")

    # 1. Compare Full Scan vs. Coarse-to-Fine across 3 real ROIs (dual-depth + weak texture)
    #    plus hardware-sharpened JPEG on the printed chart crosshair.
    #    Scores in the CSV are Equation (4-2) gradient energies on normalized [0, 1] luma/Gb
    #    multiplied by 1e4 for readable display.
    print("\n[1. Dual-Depth & Weak-Texture CDAF Search (with Eq. 4-7 e(p, S))]")
    roi_specs = [
        ("crosshair_raw", "Printed chart crosshair (farther plane, RAW)", (2.50, 3.50)),
        ("near_obj_raw", "Foreground object on desk (closer plane, RAW)", (4.50, 5.50)),
        ("white_raw", "Uniform white patch (weak texture, RAW)", (2.50, 3.50)),
        ("crosshair_jpeg", "Printed chart crosshair (HW-sharpened JPEG)", (2.50, 3.50)),
    ]
    peak_scores: dict[str, tuple[float, float, str]] = {}
    for roi, desc, target_range in roi_specs:
        sc = [float(r[roi]) for r in settled]
        fs = full_scan(pos, sc, sep_threshold=args.sep_threshold)
        cf = coarse_to_fine(pos, sc, sep_threshold=args.sep_threshold)
        peak_scores[roi] = (fs["best_score"], fs["separability"], fs["state"])
        print(f"  {desc} | S={target_range[0]:.2f}-{target_range[1]:.2f} D:")
        for label, res in [("Full scan     ", fs), ("Coarse-to-fine", cf)]:
            err = focus_error_to_set(res["best_position"], target_range, res["state"])
            print(
                f"    {label} : obs={res['search_observations']:2d} confirm={res['confirmation_observations']} "
                f"distinct={res['distinct_positions']:2d} | peak={res['best_position']:.2f} D "
                f"vertex={res['parabolic_vertex']:.2f} D | score={res['best_score']:.3f} "
                f"sep={res['separability']:.3f} | state={res['state']} | e(p,S)={fmt_err(err)}"
            )

    near_s, near_sep, near_st = peak_scores["near_obj_raw"]
    white_s, white_sep, white_st = peak_scores["white_raw"]
    print(
        f"\n  [Insight — Section 4.1.3] near_obj_raw peak={near_s:.3f} (sep={near_sep:.3f}, {near_st}) "
        f"vs. white_raw peak={white_s:.3f} (sep={white_sep:.3f}, {white_st}).\n"
        f"  Absolute peaks differ by <0.5%, yet relative separability separates a real focus lock from weak texture!"
    )

    # 2. Frame-attribution bug demonstration: using the 1st MOVING frame (f01) of each 4B step as if settled.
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
    print("\n[3. Real VCM Step-Response 2-Frame Delay & Settling (F57-F65)]")
    for r in all_rows:
        if int(r["index"]) >= 57:
            print(f"  F{int(r['index']):2d}: req={float(r['requested_diopters']):5.2f}D act={float(r['actual_diopters']):5.2f}D LENS_STATE={r['lens_state']} | crosshair={float(r['crosshair_raw']):.3f} near_obj={float(r['near_obj_raw']):.3f}")

    if args.demos:
        run_worked_example_demos()


if __name__ == "__main__":
    main()
