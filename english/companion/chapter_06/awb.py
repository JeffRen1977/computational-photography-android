#!/usr/bin/env python3
"""Chapter 06 core AWB estimation, counterexamples, crosstalk, and log-domain temporal smoothing.

Implements the explicit contracts of Chapter 06:
  - Common valid mask across all three linear channels (excluding dark, near-saturated, and clipped pixels)
  - Green-normalized Gray-World and Given-Neutral-ROI estimators (Eq. 6-3)
  - Illumination angular error in degrees from inverse gains (Eq. 6-5)
  - Fixed-stage WB + CCM application z = M D x (Eq. 6-4) with separate linear & display contracts
  - Log-domain temporal smoothing (Eq. 6-6) with invalid-estimate hold & sustained adaptation metric
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from ..chapter_03.isp import encode_srgb

FIXED_CCM = np.array(
    [
        [1.10, -0.10, 0.00],
        [-0.05, 1.10, -0.05],
        [0.00, -0.10, 1.10],
    ],
    dtype=np.float64,
)

CROSSTALK_MATRIX = np.array(
    [
        [1.00, 0.10, 0.00],
        [0.00, 1.00, 0.00],
        [0.05, 0.00, 1.00],
    ],
    dtype=np.float64,
)


def valid_mask(
    img: np.ndarray,
    clipped_mask: np.ndarray | None = None,
    lo: float = 0.01,
    hi: float = 0.98,
) -> np.ndarray:
    """Common three-channel validity mask strictly within (lo, hi) and unclipped."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 linear RGB image, got {arr.shape}")
    # Require ALL three RGB channels to pass simultaneously so color ratios stay unbiased.
    m = np.all((arr > lo) & (arr < hi) & np.isfinite(arr), axis=2)
    if clipped_mask is not None:
        m &= ~np.asarray(clipped_mask, dtype=bool)
    return m


def estimate_gains(
    img: np.ndarray,
    mask: np.ndarray,
    eps: float = 1e-6,
) -> dict:
    """Compute green-normalized WB gains g = (mu_G/mu_R, 1, mu_G/mu_B) over a common valid mask."""
    arr = np.asarray(img, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    count = int(np.sum(m))
    # Explicit failure status when the masked ROI has no valid samples.
    if count == 0:
        return {"status": "NO_VALID_REGION", "count": 0, "mean": None, "gains": None, "est_illum": None}
    means = arr[m].mean(axis=0)
    if np.any(means <= eps) or not np.all(np.isfinite(means)):
        return {"status": "NEAR_ZERO_CHANNEL", "count": count, "mean": means.tolist(), "gains": None, "est_illum": None}
    # Equation (6-3): normalize gains to green=1; estimated illuminant is elementwise inverse e_hat = 1 / g.
    g = np.array([means[1] / means[0], 1.0, means[1] / means[2]], dtype=np.float64)
    e_hat = np.array([1.0 / g[0], 1.0, 1.0 / g[2]], dtype=np.float64)
    return {
        "status": "OK",
        "count": count,
        "mean": means.tolist(),
        "gains": g.tolist(),
        "est_illum": e_hat.tolist(),
    }


def angular_error_deg(est_illum: np.ndarray, true_illum: np.ndarray) -> float:
    """Angular illumination error in degrees (Eq. 6-5). Never compare raw gains directly with e."""
    a = np.asarray(est_illum, dtype=np.float64)
    b = np.asarray(true_illum, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        raise ValueError("Illumination vectors must be nonzero")
    cos_t = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def apply_wb_and_ccm(
    img: np.ndarray,
    gains: np.ndarray,
    ccm: np.ndarray = FIXED_CCM,
) -> dict:
    """Apply diagonal WB D then CCM M (z = M D x, Eq. 6-4), keeping linear output unclipped."""
    arr = np.asarray(img, dtype=np.float64)
    g = np.asarray(gains, dtype=np.float64)
    wb = arr * g[None, None, :]
    # Linear CCM multiplication z = M D x; keep linear_z unclipped for MAE evaluation.
    lin_z = np.einsum("ij,...j->...i", np.asarray(ccm, dtype=np.float64), wb)
    oob = int(np.sum((lin_z < 0.0) | (lin_z > 1.0)))
    # Clip to [0, 1] only at display encoding so all methods share the same sRGB transfer.
    disp = encode_srgb(np.clip(lin_z, 0.0, 1.0))
    return {"wb": wb, "linear_z": lin_z, "display_srgb": disp, "out_of_range_values": oob}


def smooth_awb_sequence(
    raw_gains_seq: list[np.ndarray | None],
    true_illum_seq: list[np.ndarray],
    beta: float = 0.5,
    init_gains: np.ndarray | None = None,
    tol_deg: float = 1.0,
    confirm_frames: int = 3,
    step_frame: int = 8,
) -> dict:
    """Log-domain AWB smoothing (Eq. 6-6) with invalid-estimate hold and adaptation-frame count."""
    if not (0.0 < beta <= 1.0):
        raise ValueError("beta must lie in (0, 1]")
    if init_gains is None:
        e0 = np.asarray(true_illum_seq[0], dtype=np.float64)
        init_gains = np.array([e0[1] / e0[0], 1.0, e0[1] / e0[2]], dtype=np.float64)
    h = np.log2(np.asarray(init_gains, dtype=np.float64))
    rows = []
    consec = 0
    adapted_frame = None
    for k, (g_raw, e_true) in enumerate(zip(raw_gains_seq, true_illum_seq)):
        prev_h = h.copy()
        # Equation (6-6): hold previous log-gains when estimator returns None (e.g. occlusion);
        # otherwise step in log2 gain space with damping beta and re-pin green h[1] = 0.0.
        if g_raw is None:
            status = "HOLD_INVALID"
        else:
            h_hat = np.log2(np.asarray(g_raw, dtype=np.float64))
            h = (1.0 - beta) * h + beta * h_hat
            h[1] = 0.0
            status = "UPDATED"
        g_app = np.power(2.0, h)
        e_app = np.array([1.0 / g_app[0], 1.0, 1.0 / g_app[2]], dtype=np.float64)
        ang = angular_error_deg(e_app, e_true)
        delta_h = float(np.max(np.abs(h - prev_h)))
        if k >= step_frame:
            if ang <= tol_deg:
                consec += 1
                if consec >= confirm_frames and adapted_frame is None:
                    adapted_frame = k
            else:
                consec = 0
        rows.append({
            "frame": k,
            "status": status,
            "applied_gains": [round(float(v), 5) for v in g_app],
            "angle_deg": round(ang, 4),
            "max_log2_step": round(delta_h, 5),
        })
    return {
        "beta": beta,
        "step_frame": step_frame,
        "adapted_frame": adapted_frame,
        "frames_to_adapt": (adapted_frame - step_frame) if adapted_frame is not None else None,
        "max_step_log2": round(max(r["max_log2_step"] for r in rows), 5),
        "rows": rows,
    }


def make_synthetic_l06_scenes(crosstalk: bool = False) -> dict:
    """Construct the 16x24 Chapter 06 teaching scenes (neutral_rich, red_wall, mixed, saturated)."""
    H, W = 16, 24
    palette = np.array(
        [
            [0.30, 0.30, 0.30],
            [0.60, 0.15, 0.15],
            [0.15, 0.60, 0.15],
            [0.15, 0.15, 0.60],
        ],
        dtype=np.float64,
    )

    def build_tiled():
        # Tile the 4 reflectances every 3 columns along x (8 stripes across W=24 -> 96 neutral px).
        rho = np.zeros((H, W, 3), dtype=np.float64)
        neutral = np.zeros((H, W), dtype=bool)
        for x in range(W):
            c = (x // 3) % 4
            rho[:, x] = palette[c]
            if c == 0:
                neutral[:, x] = True
        return rho, neutral

    scenes = {}
    for name in ("neutral_rich", "red_wall", "mixed", "saturated"):
        if name == "red_wall":
            # Dominant red wall with only a 4x4 gray card at y:[4,8), x:[4,8) (left half).
            rho = np.broadcast_to(palette[1], (H, W, 3)).copy()
            neutral = np.zeros((H, W), dtype=bool)
            rho[4:8, 4:8] = palette[0]
            neutral[4:8, 4:8] = True
        else:
            rho, neutral = build_tiled()

        illum = np.zeros((H, W, 3), dtype=np.float64)
        if name == "mixed":
            # Left half x:[0,12) warm light; right half x:[12,24) cool light.
            illum[:, :12] = np.array([1.6, 1.0, 0.7])
            illum[:, 12:] = np.array([0.7, 1.0, 1.6])
            e_regions = {"left": [1.6, 1.0, 0.7], "right": [0.7, 1.0, 1.6]}
        elif name == "saturated":
            # Red channel of red patches reaches 2.0 * 0.60 = 1.20 > 1.0 (96 clipped px).
            illum[:, :] = np.array([2.0, 1.0, 0.7])
            e_regions = {"left": [2.0, 1.0, 0.7], "right": [2.0, 1.0, 0.7]}
        else:
            illum[:, :] = np.array([1.6, 1.0, 0.7])
            e_regions = {"left": [1.6, 1.0, 0.7], "right": [1.6, 1.0, 0.7]}

        raw = illum * rho
        if crosstalk:
            raw = np.einsum("ij,...j->...i", CROSSTALK_MATRIX, raw)
        # Track original sensor clipping before clamping obs to [0, 1]; ground truth ref_z = M * rho.
        clipped = np.any(raw > 1.0, axis=2)
        obs = np.clip(raw, 0.0, 1.0)
        ref_z = np.einsum("ij,...j->...i", FIXED_CCM, rho)
        scenes[name] = {
            "obs": obs,
            "clipped": clipped,
            "neutral": neutral,
            "ref_z": ref_z,
            "e_regions": e_regions,
        }
    return scenes


def experiment(output: Path) -> dict:
    """Run deterministic Chapter 06 AWB counterexample, crosstalk, and temporal smoothing checks."""
    output.mkdir(parents=True, exist_ok=True)
    scenes = make_synthetic_l06_scenes(crosstalk=False)
    table = []
    for sname, s in scenes.items():
        vm = valid_mask(s["obs"], s["clipped"])
        for method in ("unit", "gray_world", "neutral_roi"):
            if method == "unit":
                est = {"status": "OK", "count": int(vm.sum()), "gains": [1.0, 1.0, 1.0], "est_illum": [1.0, 1.0, 1.0]}
            elif method == "gray_world":
                est = estimate_gains(s["obs"], vm)
            else:
                est = estimate_gains(s["obs"], vm & s["neutral"])
            out = apply_wb_and_ccm(s["obs"], est["gains"])
            mae = float(np.mean(np.abs(out["linear_z"] - s["ref_z"])))
            ang_l = angular_error_deg(est["est_illum"], s["e_regions"]["left"])
            ang_r = angular_error_deg(est["est_illum"], s["e_regions"]["right"])
            table.append({
                "scene": sname,
                "method": method,
                "valid_count": est["count"],
                "gains": [round(v, 4) for v in est["gains"]],
                "angle_left_deg": round(ang_l, 3),
                "angle_right_deg": round(ang_r, 3),
                "linear_mae": round(mae, 5),
                "clipped_px": int(s["clipped"].sum()),
                "oob_vals": out["out_of_range_values"],
            })

    # Temporal smoothing with occlusion hold on frames 9-11
    e_old = np.array([1.6, 1.0, 0.7])
    e_new = np.array([0.8, 1.0, 1.5])
    true_seq = [e_old if k < 8 else e_new for k in range(24)]
    raw_g_seq = [
        None if k in (9, 10, 11) else np.array([e[1] / e[0], 1.0, e[1] / e[2]])
        for k, e in enumerate(true_seq)
    ]
    temporal = {
        "beta_1.0": smooth_awb_sequence(raw_g_seq, true_seq, beta=1.0),
        "beta_0.5": smooth_awb_sequence(raw_g_seq, true_seq, beta=0.5),
    }

    report = {"scenes": table, "temporal_occlusion": temporal}
    (output / "awb.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    experiment(p.parse_args().output)
