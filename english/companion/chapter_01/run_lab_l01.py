#!/usr/bin/env python3
"""Lab L01 starter & evaluation harness for real Android Camera2 RAW captures.

Maps directly to Lab L01 sections and Chapter 1 equations:
  - L01.1 (Dataset acquisition): Loads `capture_ledger.json`, `capabilities.json`,
    and unpacked 16-bit `.raw16` frames from either Route A (live capture via
    `capture_ch01.py`) or Route B (archived `ch01_a17` dataset on an Android 17
    phone, API 37).
  - L01.2 (Linear RAW profiles & filtering):
      * Linearizes one Bayer green sub-channel (G1) via Equation (1-1):
        `x = (v - b) / (w - b)` without clipping below-0 or above-1 values.
      * Scales the high-SNR 50 ms reference (`X`) to the 1 ms input (`A`) using
        the actual `SENSOR_EXPOSURE_TIME_ns` ratio `t_A / t_ref`.
      * Applies 3-sample (`B`, radius=1, Equation 1-5) and 5-sample (`C`,
        radius=2, Equation 1-6) endpoint-replicated box averages directly to `A`.
  - L01.3 (Unified region-by-region evaluation):
      * Freezes non-overlapping 0-based index sets along the `N = 128` scanline:
        flat interior `Omega_f = [0, 52) U [76, 128)` (104 samples) and edge
        transition `Omega_e = [58, 70)` (12 samples).
      * Computes `MAE_Omega(Z)` via Equation (1-7) and flat-set residual std.

Usage:
    python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_a17
"""
import argparse
import json
from pathlib import Path
import numpy as np


def box_average_1d(values: np.ndarray, radius: int) -> np.ndarray:
    """Endpoint-replicated 1D moving average of window size (2 * radius + 1).

    Implements Equations (1-5) for `radius=1` (3-sample average B) and (1-6)
    for `radius=2` (5-sample average C). Out-of-bounds indices are padded by
    repeating the first/last element (`np.pad(..., mode="edge")`).
    """
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    arr = np.asarray(values, dtype=np.float64)
    if radius == 0:
        # Radius 0 corresponds to a 1-sample identity window; return a copy.
        return arr.copy()
    # Replicate endpoint values by `radius` samples on both sides so `valid`
    # convolution returns an array of the exact same length `len(arr)`.
    padded = np.pad(arr, pad_width=radius, mode="edge")
    kernel = np.ones(2 * radius + 1, dtype=np.float64) / (2 * radius + 1)
    return np.convolve(padded, kernel, mode="valid")


def region_mae(output: np.ndarray, reference: np.ndarray, positions: list[int]) -> float:
    """Mean absolute error over zero-based index positions (Equation 1-7).

    Units match `output` and `reference` (normalized linear RAW units).
    """
    if len(output) != len(reference):
        raise ValueError("output and reference must have identical length")
    if not positions:
        raise ValueError("positions must be nonempty")
    idx = np.asarray(positions, dtype=int)
    return float(np.mean(np.abs(output[idx] - reference[idx])))


def load_linear_g1(raw_path: Path, meta: dict, black: float, white: float, cfa_code: int = 2) -> np.ndarray:
    """Load unpacked 16-bit Bayer RAW and return normalized linear G1 sub-channel.

    Reads the row-strided `RAW_SENSOR` buffer (shape `(H, W)` uint16 in DN),
    selects the first green Bayer site `G1` at `(0::2, c0::2)` yielding shape
    `(H // 2, W // 2)`, and linearizes via Equation (1-1): `(g1 - b) / (w - b)`
    with no clipping so below-black noise and above-white values stay intact.

    Camera2 CFA codes: 0=RGGB (G1 at 0,1), 1=GRBG (G1 at 0,0), 2=GBRG (G1 at 0,0), 3=BGGR (G1 at 0,1).
    """
    w, h = int(meta["width"]), int(meta["height"])
    row_stride = int(meta["row_stride"])  # bytes per row (>= 2 * w)
    buf = np.fromfile(raw_path, dtype=np.uint8)
    # Trim trailing bytes/row-padding beyond `w * 2` bytes before viewing as uint16.
    rows = buf[: h * row_stride].reshape(h, row_stride)[:, : w * 2]
    raw = rows.view(np.uint16).reshape(h, w).astype(np.float64)
    # For GRBG (1) and GBRG (2), row 0 starts with G at col 0; for RGGB (0) and BGGR (3), G is at col 1.
    c0 = 0 if cfa_code in (1, 2) else 1
    g1 = raw[0::2, c0::2]
    return (g1 - black) / (white - black)


def find_step_scanline(
    ref_g1: np.ndarray,
    row_frac: float = 0.49,
    width: int = 128,
    search_cols: tuple[int, int] = (1150, 1450),
) -> tuple[int, int]:
    """Locate a strong dark-to-light step boundary along a horizontal G1 scanline.

    For `ch01_a17` (`4080x3064` GBRG -> `1532x2040` G1), `row_frac=0.49` selects
    `row = int(1532 * 0.49) = 750`, and the peak smoothed gradient in
    `search_cols=[1150, 1450)` centers the `width=128` window at `cols=[1180, 1308)`.
    """
    row = int(ref_g1.shape[0] * row_frac)
    line = ref_g1[row, :]
    # Smooth slightly (radius=4, 9-sample box) so pixel noise does not hijack argmax(grad).
    sm = box_average_1d(line, radius=4)
    grad = np.abs(np.diff(sm))
    # Keep at least `width // 2 + 8` margin from image edges so the slice stays in bounds.
    margin = width // 2 + 8
    lo = max(margin, min(search_cols[0], len(grad) - margin - 1))
    hi = max(lo + 1, min(search_cols[1], len(grad) - margin))
    if hi - lo < 16:
        lo, hi = margin, len(grad) - margin
    center = int(np.argmax(grad[lo:hi]) + lo)
    start_col = center - width // 2
    return row, start_col


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "captures" / "ch01_a17",
        help="Extracted ch01_a17 capture directory",
    )
    parser.add_argument("--input-shot", default="1B_req_1ms_iso50", help="Noisier short-exposure shot label")
    parser.add_argument("--ref-shot", default="1B_req_50ms_iso50", help="High-SNR unsaturated reference shot label")
    parser.add_argument("--row-frac", type=float, default=0.49, help="Vertical fraction for scanline selection")
    parser.add_argument("--width", type=int, default=128, help="Number of G1 pixels in 1D scanline")
    args = parser.parse_args()

    # Load device contract (capabilities.json) and actual per-frame metadata (capture_ledger.json).
    data_dir = args.data_dir.resolve()
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    caps = json.loads((data_dir / "capabilities.json").read_text())
    cam0 = next(c for c in caps["cameras"] if c["camera_id"] == "0")
    cfa_code = int(cam0.get("cfa", 2))
    black = float(cam0["black_level_pattern"][0])
    white = float(cam0["white_level"])

    by_label = {fr["label"]: fr for fr in ledger["frames"]}
    fr_in = by_label[args.input_shot]
    fr_ref = by_label[args.ref_shot]

    in_raw = data_dir / fr_in["files"]["raw16"]
    ref_raw = data_dir / fr_ref["files"]["raw16"]
    if not in_raw.is_file() or not ref_raw.is_file():
        raise FileNotFoundError(
            f"RAW files missing in {data_dir}. Capture via capture_ch01.py or extract ch01_a17_dataset.tar.gz from Google Drive first."
        )

    # Linearize G1 plane (shape: H//2 x W//2) for input and high-SNR reference frames.
    g1_in = load_linear_g1(in_raw, fr_in["files"]["raw_meta"], black, white, cfa_code=cfa_code)
    g1_ref = load_linear_g1(ref_raw, fr_ref["files"]["raw_meta"], black, white, cfa_code=cfa_code)

    # Scale reference by actual (not requested) exposure ratio t_A / t_ref in nanoseconds.
    t_in = fr_in["actual"]["SENSOR_EXPOSURE_TIME_ns"]
    t_ref = fr_ref["actual"]["SENSOR_EXPOSURE_TIME_ns"]
    scale = float(t_in) / float(t_ref)

    # Extract 1D scanline of length `args.width` (default 128) crossing the checkerboard edge.
    row, col0 = find_step_scanline(g1_ref, row_frac=args.row_frac, width=args.width)
    A = g1_in[row, col0 : col0 + args.width]
    X = g1_ref[row, col0 : col0 + args.width] * scale

    # Apply both box averages directly to the raw input A (never cascade B into C).
    B = box_average_1d(A, radius=1)  # 3-sample average (Eq 1-5)
    C = box_average_1d(A, radius=2)  # 5-sample average (Eq 1-6)

    # Freeze 0-based index sets before scoring (L01.3):
    #   omega_f: flat interiors >= 12 samples from midpoint (`[0, 52) U [76, 128)`, 104 samples)
    #   omega_e: boundary transition spanning +/-6 samples around midpoint (`[58, 70)`, 12 samples)
    #   omega_all: full scanline (`[0, 128)`, 128 samples)
    mid = args.width // 2
    omega_f = list(range(0, mid - 12)) + list(range(mid + 12, args.width))
    omega_e = list(range(mid - 6, mid + 6))
    omega_all = list(range(args.width))

    print(f"Dataset dir: {data_dir}")
    print(f"Input shot:  {args.input_shot} (actual {t_in/1e6:.3f} ms, ISO {fr_in['actual']['SENSOR_SENSITIVITY']})")
    print(f"Ref shot:    {args.ref_shot} (actual {t_ref/1e6:.3f} ms, ISO {fr_ref['actual']['SENSOR_SENSITIVITY']}, scale={scale:.5f})")
    print(f"G1 scanline: row={row}, cols=[{col0}, {col0 + args.width}), |Omega_f|={len(omega_f)}, |Omega_e|={len(omega_e)}\n")
    # Printed columns (Table 1-7):
    #   Flat MAE : Eq (1-7) over omega_f (flat regions)
    #   Edge MAE : Eq (1-7) over omega_e (step boundary)
    #   All MAE  : Eq (1-7) over full 128-sample scanline
    #   Flat Std : std(Z - X) over omega_f (residual noise std in normalized linear RAW units)
    print(f"{'Method':24s} | {'Flat MAE':>10s} | {'Edge MAE':>10s} | {'All MAE':>10s} | {'Flat Std':>10s}")
    print("-" * 74)
    for name, Z in [("Input A (raw)", A), ("3-sample avg B (Eq 1-5)", B), ("5-sample avg C (Eq 1-6)", C)]:
        print(
            f"{name:24s} | {region_mae(Z, X, omega_f):10.6f} | {region_mae(Z, X, omega_e):10.6f} | "
            f"{region_mae(Z, X, omega_all):10.6f} | {float(np.std(Z[omega_f] - X[omega_f])):10.6f}"
        )


if __name__ == "__main__":
    main()
