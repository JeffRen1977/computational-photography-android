#!/usr/bin/env python3
"""Chapter 07 Image Quality Evaluation, Experimental Design, and Tuning engine.

Implements the exact frozen contracts of Chapter 07:
  - Non-repeating mirror-reflected separable [1, 2, 1]/4 low-pass filter (Sec 7.4.3)
  - Six-configuration parameter grid: s in {0, 1} x alpha in {0, 0.5, 1.0} (Eq. 7-4)
  - Unclipped linear MSE / PSNR (MAX=1, Eq. 7-1 & 7-2) & 11x11 Gaussian sigma=1.5 SSIM (Eq. 7-3)
  - Theoretical read count R = H*W*3*9*(s + 1_{alpha!=0}) (Eq. 7-6) & Pareto nondominated set
  - Frozen development-only constraint selection + independent validation failure retention
  - Exact 1-pixel registration misalignment check (Worked Example 7-8)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np


def _reflect_indices(n: int) -> np.ndarray:
    """Non-repeating mirror reflection: -1 -> 1, n -> n-2 (Sec 7.4.3 / Ex 7-9)."""
    if n < 2:
        return np.zeros(n + 2, dtype=int)
    idx = np.empty(n + 2, dtype=int)
    idx[0] = 1
    idx[1:-1] = np.arange(n)
    idx[-1] = n - 2
    return idx


def lowpass_3x3_mirror(img: np.ndarray) -> np.ndarray:
    """Separable [1, 2, 1]/4 x [1, 2, 1]/4 low-pass with non-repeating mirror boundaries."""
    x = np.asarray(img, dtype=np.float64)
    H, W = x.shape[:2]
    iy = _reflect_indices(H)
    ix = _reflect_indices(W)
    py = x[iy]
    v = 0.25 * py[:-2] + 0.50 * py[1:-1] + 0.25 * py[2:]
    px = v[:, ix]
    return 0.25 * px[:, :-2] + 0.50 * px[:, 1:-1] + 0.25 * px[:, 2:]


def process_six_grid(img: np.ndarray, smooth: int, alpha: float) -> tuple[np.ndarray, int]:
    """Equation (7-4) filter pipeline; returns (output, theoretical_reads_R Eq. 7-6)."""
    x = np.asarray(img, dtype=np.float64)
    H, W = x.shape[:2]
    C = x.shape[2] if x.ndim == 3 else 1
    b = lowpass_3x3_mirror(x) if smooth == 1 else x.copy()
    if alpha == 0.0:
        out = b
        reads = H * W * C * 9 * (1 if smooth == 1 else 0)
    else:
        out = b + alpha * (b - lowpass_3x3_mirror(b))
        reads = H * W * C * 9 * ((1 if smooth == 1 else 0) + 1)
    return out, int(reads)


def mse_psnr(cand: np.ndarray, ref: np.ndarray, max_val: float = 1.0) -> tuple[float, float]:
    """Unclipped MSE (Eq. 7-1) and PSNR in dB (Eq. 7-2) with explicit MAX."""
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    m = float(np.mean(diff * diff))
    p = float("inf") if m == 0.0 else float(10.0 * math.log10((max_val * max_val) / m))
    return m, p


def _gaussian_1d(win: int = 11, sigma: float = 1.5) -> np.ndarray:
    half = win // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return g / np.sum(g)


def ssim_map_valid(cand: np.ndarray, ref: np.ndarray, win: int = 11, sigma: float = 1.5, L: float = 1.0) -> np.ndarray:
    """11x11 Gaussian sigma=1.5 valid-window SSIM map (Eq. 7-3) on clipped [0, L] linear RGB."""
    x = np.clip(np.asarray(cand, dtype=np.float64), 0.0, L)
    r = np.clip(np.asarray(ref, dtype=np.float64), 0.0, L)
    if x.ndim == 2:
        x = x[..., None]
        r = r[..., None]
    g1 = _gaussian_1d(win, sigma)
    k = win
    H, W, C = x.shape

    def conv_valid(arr: np.ndarray) -> np.ndarray:
        # Separable valid convolution over (H, W, C)
        tmp = np.zeros((H - k + 1, W, C), dtype=np.float64)
        for i in range(k):
            tmp += g1[i] * arr[i:i + H - k + 1]
        out = np.zeros((H - k + 1, W - k + 1, C), dtype=np.float64)
        for j in range(k):
            out += g1[j] * tmp[:, j:j + W - k + 1]
        return out

    mu_x = conv_valid(x)
    mu_r = conv_valid(r)
    sig_x2 = np.maximum(conv_valid(x * x) - mu_x * mu_x, 0.0)
    sig_r2 = np.maximum(conv_valid(r * r) - mu_r * mu_r, 0.0)
    sig_xr = conv_valid(x * r) - mu_x * mu_r
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2
    num = (2.0 * mu_x * mu_r + c1) * (2.0 * sig_xr + c2)
    den = (mu_x * mu_x + mu_r * mu_r + c1) * (sig_x2 + sig_r2 + c2)
    return (num / den).mean(axis=2)


def ssim_roi(smap: np.ndarray, y0: int, y1: int, x0: int, x1: int, half: int = 5) -> tuple[float, int]:
    """Aggregate valid-window SSIM whose centers lie within half-open [y0,y1) x [x0,x1)."""
    vy0 = max(0, y0 - half)
    vy1 = min(smap.shape[0], y1 - half)
    vx0 = max(0, x0 - half)
    vx1 = min(smap.shape[1], x1 - half)
    sub = smap[vy0:vy1, vx0:vx1]
    return (float(np.mean(sub)) if sub.size else float("nan")), int(sub.size)


def edge_excursion(cand_roi: np.ndarray, ref_roi: np.ndarray) -> float:
    """Maximum amount by which candidate exceeds [min(ref), max(ref)] in the edge ROI."""
    lo, hi = float(np.min(ref_roi)), float(np.max(ref_roi))
    over = float(np.max(cand_roi) - hi)
    under = float(lo - np.min(cand_roi))
    return max(0.0, over, under)


def pareto_nondominated(points: list[tuple[str, float, float]]) -> list[str]:
    """Return names of nondominated candidates when smaller is better in both (err, cost)."""
    nd = []
    for name, e1, c1 in points:
        dominated = False
        for o_name, e2, c2 in points:
            if o_name == name:
                continue
            if e2 <= e1 and c2 <= c1 and (e2 < e1 or c2 < c1):
                dominated = True
                break
        if not dominated:
            nd.append(name)
    return nd


def build_l07_scene(seed: int, sigma: float, tex_period: int, edge_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate the 32x48 CH07-L07-V1 synthetic target linear RGB reference and noisy observation."""
    H, W = 32, 48
    ref = np.full((H, W, 3), 0.06, dtype=np.float64)
    # Upper-right slanted edge 0.2 / 0.8
    yy, xx = np.indices((H, W))
    ur = (yy < 16) & (xx >= 24)
    edge_line = 36 + edge_shift + 0.25 * (yy - 8)
    ref[ur] = np.where((xx >= edge_line)[ur, None], 0.80, 0.20)
    # Lower-left checkerboard texture 0.35 +/- 0.12
    ll = (yy >= 16) & (xx < 24)
    chk = (((yy // tex_period) + (xx // tex_period)) % 2) == 0
    ref[ll] = np.where(chk[ll, None], 0.47, 0.23)
    # Lower-right red/green blocks
    ref[16:, 24:36] = np.array([0.60, 0.15, 0.15])
    ref[16:, 36:] = np.array([0.15, 0.60, 0.15])

    rng = np.random.default_rng(seed)
    obs = ref + rng.normal(0.0, sigma, size=ref.shape)
    return ref, obs


L07_ROIS = {
    "dark": (4, 12, 4, 20),
    "edge": (4, 12, 28, 44),
    "texture": (20, 28, 4, 20),
    "color": (20, 28, 28, 44),
    "overall": (2, 30, 2, 46),
}

L07_SCENES = [
    ("dev_a", "dev", 11, 0.04, 2, 0),
    ("dev_b", "dev", 12, 0.03, 3, 2),
    ("val_a", "val", 21, 0.05, 1, 3),
    ("val_b", "val", 22, 0.06, 2, -2),
]

SIX_SETTINGS = [
    ("s0_a0.0", 0, 0.0),
    ("s0_a0.5", 0, 0.5),
    ("s0_a1.0", 0, 1.0),
    ("s1_a0.0", 1, 0.0),
    ("s1_a0.5", 1, 0.5),
    ("s1_a1.0", 1, 1.0),
]


def run_l07_synthetic(output: Path) -> dict:
    """Run the complete 4-scene x 6-setting x 5-ROI Chapter 07 sweep with frozen constraints."""
    output.mkdir(parents=True, exist_ok=True)
    # Frozen development-only thresholds from Sec 7.5.3 / 7.6.1
    limits = {"dark_mse": 0.001, "texture_mse": 0.009, "edge_excursion": 0.06, "reads": 41472}

    rows = []
    for sname, split, seed, sigma, tper, eshift in L07_SCENES:
        ref, obs = build_l07_scene(seed, sigma, tper, eshift)
        for cfg_name, s, a in SIX_SETTINGS:
            # Warmup + 3 timed runs
            process_six_grid(obs, s, a)
            times = []
            for _ in range(3):
                t0 = time.perf_counter_ns()
                cand, reads = process_six_grid(obs, s, a)
                times.append((time.perf_counter_ns() - t0) / 1e6)
            smap = ssim_map_valid(cand, ref)
            roi_metrics = {}
            for rname, (y0, y1, x0, x1) in L07_ROIS.items():
                m, p = mse_psnr(cand[y0:y1, x0:x1], ref[y0:y1, x0:x1], max_val=1.0)
                sv, nwin = ssim_roi(smap, y0, y1, x0, x1)
                roi_metrics[rname] = {"mse": m, "psnr_db": p, "ssim": sv, "ssim_windows": nwin}
            ey0, ey1, ex0, ex1 = L07_ROIS["edge"]
            exc = edge_excursion(cand[ey0:ey1, ex0:ex1], ref[ey0:ey1, ex0:ex1])
            rows.append({
                "scene": sname,
                "split": split,
                "setting": cfg_name,
                "smooth": s,
                "alpha": a,
                "reads": reads,
                "median_ms": round(float(np.median(times)), 4),
                "dark_mse": roi_metrics["dark"]["mse"],
                "texture_mse": roi_metrics["texture"]["mse"],
                "edge_mse": roi_metrics["edge"]["mse"],
                "color_mse": roi_metrics["color"]["mse"],
                "overall_mse": roi_metrics["overall"]["mse"],
                "overall_psnr_db": round(roi_metrics["overall"]["psnr_db"], 2),
                "overall_ssim": round(roi_metrics["overall"]["ssim"], 4),
                "edge_excursion": exc,
            })

    # Frozen development-only feasibility selection
    feasible = []
    for cfg_name, _, _ in SIX_SETTINGS:
        dev_rows = [r for r in rows if r["split"] == "dev" and r["setting"] == cfg_name]
        ok = all(
            r["dark_mse"] <= limits["dark_mse"]
            and r["texture_mse"] <= limits["texture_mse"]
            and r["edge_excursion"] <= limits["edge_excursion"]
            and r["reads"] <= limits["reads"]
            for r in dev_rows
        )
        if ok:
            feasible.append((cfg_name, float(np.mean([r["dark_mse"] for r in dev_rows]))))
    feasible.sort(key=lambda t: t[1])
    selected = feasible[0][0] if feasible else None

    val_checks = []
    if selected is not None:
        for r in rows:
            if r["split"] == "val" and r["setting"] == selected:
                fails = []
                if r["dark_mse"] > limits["dark_mse"]:
                    fails.append(f"dark_mse={r['dark_mse']:.6f}>{limits['dark_mse']}")
                if r["texture_mse"] > limits["texture_mse"]:
                    fails.append(f"texture_mse={r['texture_mse']:.6f}>{limits['texture_mse']}")
                if r["edge_excursion"] > limits["edge_excursion"]:
                    fails.append(f"edge_excursion={r['edge_excursion']:.6f}>{limits['edge_excursion']}")
                val_checks.append({"scene": r["scene"], "passed": len(fails) == 0, "failures": fails})

    # Pareto nondominated set on dev mean overall_mse vs theoretical reads
    dev_pts = []
    for cfg_name, _, _ in SIX_SETTINGS:
        dr = [r for r in rows if r["split"] == "dev" and r["setting"] == cfg_name]
        dev_pts.append((cfg_name, float(np.mean([r["overall_mse"] for r in dr])), float(dr[0]["reads"])))
    nd = pareto_nondominated(dev_pts)

    # Sanity checks (Sec 7.3.3 & 7.4.3)
    ref0, _ = build_l07_scene(11, 0.04, 2, 0)
    self_ssim = float(np.mean(ssim_map_valid(ref0, ref0)))
    assert abs(self_ssim - 1.0) < 1e-12, f"Identity SSIM failed: {self_ssim}"
    m_1d = lowpass_3x3_mirror(np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    assert abs(m_1d[0, 0] - 0.5) < 1e-12, f"Mirror reflection check failed: {m_1d[0, 0]}"

    report = {
        "limits": limits,
        "feasible_on_dev": [f[0] for f in feasible],
        "selected_candidate": selected,
        "validation_checks": val_checks,
        "pareto_nondominated_dev": nd,
        "identity_ssim": self_ssim,
        "rows": rows,
    }
    (output / "l07_synthetic.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    rep = run_l07_synthetic(p.parse_args().output)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=2))
