#!/usr/bin/env python3
"""Lab L01 starter & evaluation harness for real Android Camera2 RAW captures.

Maps directly to Lab L01 sections and Chapter 1 equations:
  - L01.1 (Dataset acquisition): Loads `capture_ledger.json`, `capabilities.json`,
    and `ch01_summary.json` from Route A (live capture via `capture_ch01.py`) or
    Route B (archived `ch01_a17` dataset on an Android 17 phone, API 37).
    Frame data comes from the unpacked 16-bit `.raw16` frames when they are
    present; otherwise the runner falls back, with no download, to
    `ch01_l01_scanline.npz`, which stores the same real 128-pixel G1 scanline
    (raw DN, all 12 frames, < 5 KB) as it appears in the `.raw16` archive.
  - L01.2 (Linear RAW profiles & filtering):
      * Linearizes one Bayer green sub-channel (G1) with the L01.2 rule
        `x = (v - b) / (w - b)` (black level b, white level w) without clipping
        below-0 or above-1 values, so the values stay proportional to the
        photoelectron count of Equation (1-1).
      * Scales the high-SNR 50 ms reference (`X`) to the 1 ms input (`A`) using
        the actual `SENSOR_EXPOSURE_TIME_ns` ratio `t_A / t_ref`.
      * Applies 3-sample (`B`, radius=1, Equation 1-5) and 5-sample (`C`,
        radius=2, Equation 1-6) endpoint-replicated box averages directly to `A`.
  - L01.3 (Unified region-by-region evaluation and metadata audit):
      * Freezes non-overlapping 0-based index sets along the `N = 128` scanline:
        flat interior `Omega_f = [0, 52) U [76, 128)` (104 samples) and edge
        transition `Omega_e = [58, 70)` (12 samples).
      * Prints Table 1-7: `MAE_Omega(Z)` via Equation (1-7) and the flat-set
        residual std `std(Z - X)` over `Omega_f` (a 1D scanline metric; it is
        NOT the 2D `flat_patch_g1_std` of the 32 x 32 white patch).
      * Prints the Exp 1B request-vs-result audit and the Exp 1C
        exposure-vs-gain audit.
      * Writes `lab_l01_scanline.png` (A/B/C/X with Omega_f and Omega_e shaded,
        Figure 1-11 in the book) and `lab_l01_tables.md` to `--out-dir`.

Usage:
    python3 english/companion/chapter_01/run_lab_l01.py
    python3 english/companion/chapter_01/run_lab_l01.py --data-dir english/data/captures/ch01_a17
    python3 english/companion/chapter_01/run_lab_l01.py --source npz      # force the bundled scanline
    python3 english/companion/chapter_01/run_lab_l01.py --export-scanline # rebuild the .npz from .raw16
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

SCANLINE_NPZ = "ch01_l01_scanline.npz"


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


def sanity_checks() -> None:
    """L01.5 checks (1) and (2), plus the input validation of region_mae; raises AssertionError on failure."""
    const = np.full(9, 0.25)
    for r in (0, 1, 2, 4):
        assert np.allclose(box_average_1d(const, r), const), f"constant array changed at radius {r}"
    x = np.array([0.0, 1.0, 0.0, 2.0, 5.0])
    y = box_average_1d(x, 0)
    assert np.array_equal(y, x) and y is not x, "radius 0 must return an unchanged copy"
    assert np.allclose(box_average_1d(x, 1), [1 / 3, 1 / 3, 1, 7 / 3, 4]), "endpoint replication broken"
    for bad in (lambda: box_average_1d(x, -1), lambda: region_mae(x, x[:4], [0]), lambda: region_mae(x, x, [])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid input was not rejected")
    print("Sanity checks (L01.5): (1) constant stays constant, (2) radius 0 is the identity, "
          "endpoint replication, and input validation ... PASS")


def g1_origin(cfa_code: int) -> int:
    """Column of the first green site in Bayer row 0.

    Camera2 CFA codes: 0=RGGB (G1 at 0,1), 1=GRBG (G1 at 0,0), 2=GBRG (G1 at 0,0), 3=BGGR (G1 at 0,1).
    """
    return 0 if cfa_code in (1, 2) else 1


def load_g1_dn(raw_path: Path, meta: dict, cfa_code: int = 2) -> np.ndarray:
    """Load unpacked 16-bit Bayer RAW and return the G1 sub-channel in raw DN.

    Reads the row-strided `RAW_SENSOR` buffer (shape `(H, W)` uint16 in DN) and
    selects the first green Bayer site `G1` at `(0::2, c0::2)`, giving shape
    `(H // 2, W // 2)`.
    """
    w, h = int(meta["width"]), int(meta["height"])
    row_stride = int(meta["row_stride"])  # bytes per row (>= 2 * w)
    buf = np.fromfile(raw_path, dtype=np.uint8)
    # Trim trailing bytes/row-padding beyond `w * 2` bytes before viewing as uint16.
    rows = buf[: h * row_stride].reshape(h, row_stride)[:, : w * 2]
    raw = rows.view(np.uint16).reshape(h, w)
    return raw[0::2, g1_origin(cfa_code)::2]


def linearize(dn: np.ndarray, black: float, white: float) -> np.ndarray:
    """L01.2 linearization `x = (v - b) / (w - b)`, deliberately without clipping."""
    return (np.asarray(dn, dtype=np.float64) - black) / (white - black)


def load_linear_g1(raw_path: Path, meta: dict, black: float, white: float, cfa_code: int = 2) -> np.ndarray:
    """Normalized linear G1 plane: `load_g1_dn` followed by `linearize`.

    Below-black noise and above-white values stay intact (no clipping).
    """
    return linearize(load_g1_dn(raw_path, meta, cfa_code), black, white)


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
    line = np.asarray(ref_g1[row, :], dtype=np.float64)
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


def raw_files_present(data_dir: Path, frames: list[dict]) -> bool:
    return all((data_dir / fr["files"]["raw16"]).is_file() for fr in frames)


def scanlines_from_raw(data_dir, by_label, labels, ref_label, cfa_code, row_frac, width):
    """Return (row, col0, {label: G1 DN scanline}) cut from the full `.raw16` frames."""
    ref = by_label[ref_label]
    ref_dn = load_g1_dn(data_dir / ref["files"]["raw16"], ref["files"]["raw_meta"], cfa_code)
    row, col0 = find_step_scanline(ref_dn, row_frac=row_frac, width=width)
    lines = {}
    for label in labels:
        fr = by_label[label]
        g = ref_dn if label == ref_label else load_g1_dn(data_dir / fr["files"]["raw16"], fr["files"]["raw_meta"], cfa_code)
        lines[label] = np.array(g[row, col0 : col0 + width], dtype=np.uint16)
    return row, col0, lines


def scanlines_from_npz(npz_path: Path, row_frac: float, width: int):
    """Return (row, col0, {label: G1 DN scanline}) from the bundled real scanline file."""
    z = np.load(npz_path, allow_pickle=False)
    if int(z["width"]) != width or abs(float(z["row_frac"]) - row_frac) > 1e-9:
        raise SystemExit(
            f"{npz_path.name} only stores the default scanline (row_frac={float(z['row_frac'])}, width={int(z['width'])}). "
            "Extract the .raw16 archive (Lab L01.1 Route B) to choose another scanline."
        )
    labels = [str(s) for s in z["labels"]]
    return int(z["row"]), int(z["col0"]), {lab: z["g1_dn"][i] for i, lab in enumerate(labels)}


def export_scanline_npz(data_dir, ledger, cfa_code, black, white, row_frac, width) -> Path:
    """Rebuild `ch01_l01_scanline.npz` (all 12 frames) from the `.raw16` archive."""
    by_label = {fr["label"]: fr for fr in ledger["frames"]}
    labels = [fr["label"] for fr in ledger["frames"]]
    row, col0, lines = scanlines_from_raw(data_dir, by_label, labels, "1B_req_50ms_iso50", cfa_code, row_frac, width)
    out = data_dir / SCANLINE_NPZ
    np.savez_compressed(
        out,
        labels=np.array(labels),
        g1_dn=np.stack([lines[lab] for lab in labels]).astype(np.uint16),
        exposure_ns=np.array([by_label[lab]["actual"]["SENSOR_EXPOSURE_TIME_ns"] for lab in labels], dtype=np.int64),
        iso=np.array([by_label[lab]["actual"]["SENSOR_SENSITIVITY"] for lab in labels], dtype=np.int32),
        row=row,
        col0=col0,
        width=width,
        row_frac=row_frac,
        black=black,
        white=white,
        cfa_code=cfa_code,
        note=np.array(
            "ch01_a17 G1 scanline in raw DN (GBRG, G1 = even rows/even cols of the 4080x3064 RAW_SENSOR frame); "
            "rows are frames in capture_ledger.json order. Rebuild with run_lab_l01.py --export-scanline."
        ),
    )
    return out


def fmt_ms(ns):
    return "AUTO" if ns is None else f"{ns / 1e6:.3f}"


def audit_exp_1b(summary: dict) -> list[str]:
    """Exp 1B request-vs-result audit rows (all 12 frames) as Markdown table lines."""
    lines = [
        "| # | Shot | Req Exp (ms) | Act Exp (ms) | Δ Exp (%) | Req ISO | Act ISO | RAW Sat (%) | Finding |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for f in summary["frames"]:
        req, act, d = f["req_exp_ns"], f["act_exp_ns"], f["exp_diff_pct"]
        if req is None:
            finding = "auto 3A baseline (no request to audit)"
        elif d is not None and d > 1.0:
            finding = "CLAMPED up to sensor minimum"
        elif f["raw_sat_pct"] > 0.1:
            finding = "honored, but highlights SATURATED"
        elif d is not None and abs(d) >= 0.1:
            finding = "rounded to row-readout step"
        else:
            finding = "honored"
        lines.append(
            f"| {f['index']} | {f['label']} | {fmt_ms(req)} | {fmt_ms(act)} | "
            f"{'—' if d is None else f'{d:+.2f}'} | {f['req_iso'] if f['req_iso'] is not None else 'AUTO'} | "
            f"{f['act_iso']} | {f['raw_sat_pct']:.2f} | {finding} |"
        )
    return lines


def audit_exp_1c(summary: dict) -> list[str]:
    """Exp 1C exposure-vs-gain audit (flat_patch_g1_* = 2D 32 x 32 white G1 patch)."""
    fr = {f["label"]: f for f in summary["frames"]}
    shots = ["1C_exp_0p5x_iso_1x", "1C_exp_1p0x_iso_1x", "1C_exp_2p0x_iso_1x", "1C_exp_0p5x_iso_2x"]
    lines = [
        "| Shot | Act Exp (ms) | Act ISO | Exp × ISO / 100 (ms) | RAW Mean | Patch Mean | Patch Std (2D) | Patch SNR | JPEG Luma |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in shots:
        f = fr[s]
        lines.append(
            f"| {s} | {f['act_exp_ns'] / 1e6:.3f} | {f['act_iso']} | {f['act_exp_ns'] / 1e6 * f['act_iso'] / 100:.3f} | "
            f"{f['raw_norm_mean']:.4f} | {f['flat_patch_g1_mean']:.4f} | {f['flat_patch_g1_std']:.5f} | "
            f"{f['flat_patch_g1_snr']:.2f} | {f['jpeg_luma_mean']:.1f} |"
        )
    a, b = fr["1C_exp_1p0x_iso_1x"], fr["1C_exp_0p5x_iso_2x"]
    lines.append("")
    lines.append(
        f"10 ms / ISO 100 vs 5 ms / ISO 200: RAW mean {a['raw_norm_mean']:.4f} vs {b['raw_norm_mean']:.4f} "
        f"(matched brightness), patch SNR {a['flat_patch_g1_snr']:.2f} vs {b['flat_patch_g1_snr']:.2f} "
        f"(ratio {a['flat_patch_g1_snr'] / b['flat_patch_g1_snr']:.3f}; shot-noise limit sqrt(2) = {math.sqrt(2):.3f})."
    )
    return lines


def plot_scanline(path: Path, A, B, C, X, omega_f, omega_e, title: str, t_in_ms: float, t_ref_ms: float) -> bool:
    """A/B/C/X overlay with Omega_f and Omega_e shaded; returns False if matplotlib is missing."""
    try:
        import sys

        import matplotlib

        if (
            "ipykernel" not in sys.modules
            and "google.colab" not in sys.modules
            and "inline" not in matplotlib.get_backend().lower()
        ):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    n = np.arange(len(A))
    k = 1e3  # plot in units of 10^-3 normalized linear RAW
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (lo, hi) in zip(axes, [(0, len(A) - 1), (min(omega_e) - 10, max(omega_e) + 10)]):
        for i0, i1 in _runs(omega_f):
            ax.axvspan(i0 - 0.5, i1 + 0.5, color="#2e7d32", alpha=0.09, lw=0)
        for i0, i1 in _runs(omega_e):
            ax.axvspan(i0 - 0.5, i1 + 0.5, color="#c62828", alpha=0.12, lw=0)
        ax.plot(n, A * k, color="#9e9e9e", lw=0.9, marker="o", ms=2.2, label=f"A: {t_in_ms:.3f} ms input")
        ax.plot(n, B * k, color="#1565c0", lw=1.4, label="B: 3-sample average")
        ax.plot(n, C * k, color="#ef6c00", lw=1.4, label="C: 5-sample average")
        ax.plot(n, X * k, color="black", lw=1.6, ls="--", label=f"X: scaled {t_ref_ms:.2f} ms reference")
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.set_xlabel("Scanline index n (G1 pixels)")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel(r"Linear RAW value ($\times 10^{-3}$)")
    axes[0].set_title(title, fontsize=10)
    axes[1].set_title(r"Zoom on the step: $\Omega_e$ = [58, 70)", fontsize=10)
    ymin, ymax = axes[0].get_ylim()
    ylab = ymin + 0.5 * (ymax - ymin)
    for x, name, color in [(26, r"$\Omega_f$", "#2e7d32"), (102, r"$\Omega_f$", "#2e7d32"), (min(omega_e) + 3, r"$\Omega_e$", "#c62828")]:
        axes[0].text(x, ylab, name, color=color, ha="center", va="center", fontsize=13)
    axes[1].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def _runs(idx: list[int]):
    """Contiguous [start, end] runs of a sorted index list."""
    out, start = [], idx[0]
    for a, b in zip(idx, idx[1:] + [None]):
        if b != a + 1:
            out.append((start, a))
            start = b
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "captures" / "ch01_a17",
        help="ch01_a17 capture directory (JSON ledgers always; .raw16 frames optional)",
    )
    parser.add_argument("--input-shot", default="1B_req_1ms_iso50", help="Noisier short-exposure shot label")
    parser.add_argument("--ref-shot", default="1B_req_50ms_iso50", help="High-SNR unsaturated reference shot label")
    parser.add_argument("--row-frac", type=float, default=0.49, help="Vertical fraction for scanline selection (.raw16 only)")
    parser.add_argument("--width", type=int, default=128, help="Number of G1 pixels in 1D scanline")
    parser.add_argument(
        "--source",
        choices=["auto", "raw", "npz"],
        default="auto",
        help=f"auto: .raw16 if present, else {SCANLINE_NPZ}; raw/npz force one source",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Where to write the figure and tables (default: --data-dir)")
    parser.add_argument("--no-plot", action="store_true", help="Skip writing lab_l01_scanline.png")
    parser.add_argument("--export-scanline", action="store_true", help=f"Rebuild {SCANLINE_NPZ} from .raw16 and exit")
    args = parser.parse_args()

    # Load device contract (capabilities.json) and actual per-frame metadata (capture_ledger.json).
    data_dir = args.data_dir.resolve()
    ledger = json.loads((data_dir / "capture_ledger.json").read_text())
    caps = json.loads((data_dir / "capabilities.json").read_text())
    cam0 = next(c for c in caps["cameras"] if c["camera_id"] == "0")
    cfa_code = int(cam0.get("cfa", 2))
    black = float(cam0["black_level_pattern"][0])
    white = float(cam0["white_level"])

    if args.export_scanline:
        out = export_scanline_npz(data_dir, ledger, cfa_code, black, white, args.row_frac, args.width)
        print(f"Wrote {out} ({out.stat().st_size} bytes)")
        return

    by_label = {fr["label"]: fr for fr in ledger["frames"]}
    fr_in = by_label[args.input_shot]
    fr_ref = by_label[args.ref_shot]
    have_raw = raw_files_present(data_dir, [fr_in, fr_ref])
    npz_path = data_dir / SCANLINE_NPZ
    source = args.source
    if source == "auto":
        source = "raw" if have_raw else "npz"
    if source == "raw" and not have_raw:
        raise FileNotFoundError(
            f"RAW files missing in {data_dir}. Capture via capture_ch01.py or extract ch01_a17_dataset.tar.gz from Google Drive first."
        )
    if source == "npz" and not npz_path.is_file():
        raise FileNotFoundError(f"{npz_path} not found and no .raw16 frames to fall back on.")

    # Cut the 1D G1 scanline (raw DN) crossing the checkerboard edge, then linearize without clipping.
    labels = [args.input_shot, args.ref_shot]
    if source == "raw":
        row, col0, lines = scanlines_from_raw(data_dir, by_label, labels, args.ref_shot, cfa_code, args.row_frac, args.width)
        source_desc = "full .raw16 frames"
    else:
        row, col0, lines = scanlines_from_npz(npz_path, args.row_frac, args.width)
        source_desc = f"{SCANLINE_NPZ} (real ch01_a17 scanline; no archive needed)"

    # Scale reference by actual (not requested) exposure ratio t_A / t_ref in nanoseconds.
    t_in = fr_in["actual"]["SENSOR_EXPOSURE_TIME_ns"]
    t_ref = fr_ref["actual"]["SENSOR_EXPOSURE_TIME_ns"]
    scale = float(t_in) / float(t_ref)
    A = linearize(lines[args.input_shot], black, white)
    X = linearize(lines[args.ref_shot], black, white) * scale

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

    summary_path = data_dir / "ch01_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    ref_sat = ""
    if summary:
        fr = next((f for f in summary["frames"] if f["label"] == args.ref_shot), None)
        if fr is not None:
            ref_sat = f", frame RAW sat {fr['raw_sat_pct']:.2f}%"
    ref_max = int(np.max(lines[args.ref_shot]))

    sanity_checks()
    print(f"Dataset dir: {data_dir}")
    print(f"Source:      {source_desc}")
    print(f"Input shot:  {args.input_shot} (actual {t_in/1e6:.3f} ms, ISO {fr_in['actual']['SENSOR_SENSITIVITY']})")
    print(f"Ref shot:    {args.ref_shot} (actual {t_ref/1e6:.3f} ms, ISO {fr_ref['actual']['SENSOR_SENSITIVITY']}, scale={scale:.5f}{ref_sat}, scanline max {ref_max} DN < white {int(white)})")
    print(f"G1 scanline: row={row}, cols=[{col0}, {col0 + args.width}), |Omega_f|={len(omega_f)}, |Omega_e|={len(omega_e)}\n")

    # Printed columns (Table 1-7), all in normalized linear RAW units:
    #   Flat MAE    : Eq (1-7) over omega_f (flat regions)
    #   Edge MAE    : Eq (1-7) over omega_e (step boundary)
    #   All MAE     : Eq (1-7) over full 128-sample scanline
    #   Flat ResStd : std(Z - X) over omega_f on this 1D scanline ("flat-set residual std").
    #                 Not the same quantity as flat_patch_g1_std (2D 32 x 32 white patch, Exp 1C).
    print("Table 1-7: spatial filtering on the frozen scanline (normalized linear RAW units)")
    print(f"{'Method':24s} | {'Flat MAE':>10s} | {'Edge MAE':>10s} | {'All MAE':>10s} | {'Flat ResStd':>11s}")
    print("-" * 75)
    md = [
        "## Table 1-7: Lab L01 spatial filtering (normalized linear RAW units)",
        "",
        f"Source: {source_desc}; G1 row {row}, cols [{col0}, {col0 + args.width}); "
        f"input {args.input_shot}, reference {args.ref_shot} x {scale:.5f}.",
        "",
        "| Method | Flat-set MAE (Ω_f) | Edge-set MAE (Ω_e) | Full-scanline MAE | Flat-set residual std (Ω_f) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, Z in [("Input A (raw)", A), ("3-sample avg B (Eq 1-5)", B), ("5-sample avg C (Eq 1-6)", C)]:
        vals = [region_mae(Z, X, omega_f), region_mae(Z, X, omega_e), region_mae(Z, X, omega_all), float(np.std(Z[omega_f] - X[omega_f]))]
        print(f"{name:24s} | {vals[0]:10.6f} | {vals[1]:10.6f} | {vals[2]:10.6f} | {vals[3]:11.6f}")
        md.append(f"| {name} | " + " | ".join(f"{v:.6f}" for v in vals) + " |")

    if summary:
        t1b, t1c = audit_exp_1b(summary), audit_exp_1c(summary)
        print("\nExp 1B request-vs-result audit (from ch01_summary.json / capture_ledger.json)")
        print("\n".join(t1b))
        print("\nExp 1C exposure-vs-gain audit (Patch = 2D 32 x 32 white G1 patch, rows 740:772, cols 1340:1372)")
        print("\n".join(t1c))
        md += ["", "## Exp 1B: request-vs-result audit", ""] + t1b
        md += ["", "## Exp 1C: exposure vs. gain (2D 32 x 32 white G1 patch)", ""] + t1c

    out_dir = (args.out_dir or data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lab_l01_tables.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {out_dir / 'lab_l01_tables.md'}")
    if not args.no_plot:
        fig_path = out_dir / "lab_l01_scanline.png"
        title = f"ch01_a17 G1 row {row}, cols [{col0}, {col0 + args.width}): A, B, C vs. reference X"
        if plot_scanline(fig_path, A, B, C, X, omega_f, omega_e, title, t_in / 1e6, t_ref / 1e6):
            print(f"Wrote {fig_path}")
        else:
            print("matplotlib not installed; skipped lab_l01_scanline.png (pip install matplotlib)")


if __name__ == "__main__":
    main()
