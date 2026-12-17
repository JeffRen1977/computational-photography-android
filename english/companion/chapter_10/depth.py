"""T11 rectified integer disparity, left-right consistency, and depth uncertainty.

Maps to Chapter 10 (Lab L10.1–L10.2, Sections 10.3.3–10.4, Worked Examples 10-4..10-12):
  - `match`: rectified row-wise 3x3 SAD matching with cost (< 0.04) and runner-up margin (> 0.01) gates.
  - `stereo`: bidirectional left-right consistency check (|d_L(x) - d_R(x - d_L)| <= 0.5 px).
  - `depth_from_disparity`: metric triangulation Z = f * B / d and first-order uncertainty
    sigma_Z = (f * B / d^2) * sigma_d, keeping invalid/non-positive disparities as explicit NaN.
  - `experiment`: 24x32 synthetic rectified baseline (f = 120 px, B = 0.06 m, d = 4 -> Z = 1.8 m,
    perturbed f = 132 px -> Z = 1.98 m) writing `stereo.npz` and `depth.json`.
"""
import argparse, json
from pathlib import Path
import numpy as np
from ..chapter_08.registration import remap


def match(reference, source, max_disparity=6, direction=-1):
    """Find per-pixel integer disparity along rectified scanlines using 3x3 SAD.

    Parameters:
      reference, source: 2D grayscale float arrays (H, W), normalized to [0, 1].
      max_disparity: maximum non-negative integer shift searched (d in 0..max_disparity).
      direction: -1 for left-to-right lookup (source at x - d) or +1 for reverse pass (source at x + d).

    Returns:
      disp: (H, W) float array of best-cost integer disparities (0 at 1-px border).
      valid: (H, W) bool mask requiring min SAD < 0.04 and runner-up gap > 0.01.
      margin: (H, W) float array of (second_best_SAD - best_SAD).
    """
    a = np.asarray(reference, float)
    b = np.asarray(source, float)
    if a.shape != b.shape or a.ndim != 2 or direction not in (-1, 1):
        raise ValueError('rectified matching contract')
    h, w = a.shape
    disp = np.zeros((h, w))
    valid = np.zeros((h, w), bool)
    margin = np.zeros((h, w))
    # Restrict evaluation to interior pixels with full 3x3 window support [1..h-2, 1..w-2]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            scores = []
            for d in range(max_disparity + 1):
                sx = x + direction * d
                # Only score candidates whose 3x3 patch in `source` stays fully inside [1, w-2]
                if 1 <= sx < w - 1:
                    scores.append((float(np.mean(abs(a[y - 1:y + 2, x - 1:x + 2] - b[y - 1:y + 2, sx - 1:sx + 2]))), d))
            # Python tuple sort orders by SAD first, then breaks exact ties toward smaller d
            scores.sort()
            if len(scores) > 1:
                disp[y, x] = scores[0][1]
                margin[y, x] = scores[1][0] - scores[0][0]
                # Require both low residual (< 0.04) and uniqueness above runner-up (> 0.01)
                valid[y, x] = scores[0][0] < .04 and margin[y, x] > .01
    return disp, valid, margin


def stereo(left, right, max_disparity=6):
    """Run forward/backward rectified matching and enforce left-right consistency.

    Forward pass searches x - d in `right`; reverse pass searches x + d_R in `left`.
    A pixel (y, x) survives only if both passes are valid and |d_L(y, x) - d_R(y, x - d_L)| <= 0.5 px.
    """
    d, v, margin = match(left, right, max_disparity, -1)
    back, bv, _ = match(right, left, max_disparity, 1)
    h, w = d.shape
    yy, xx = np.indices((h, w))
    sx = np.clip((xx - d).astype(int), 0, w - 1)
    consistent = bv[yy, sx] & (abs(d - back[yy, sx]) <= .5)
    return d, v & consistent, margin


def depth_from_disparity(disparity, valid, focal_px, baseline_m, sigma_d=.25):
    """Convert rectified disparity (px) to metric depth Z (m) and first-order uncertainty sigma_Z (m).

    Non-positive, non-finite, or flagged-invalid disparities remain False in `v` and NaN in `z`/`sigma`
    so they are never silently turned into distant finite depths.
    """
    if focal_px <= 0 or baseline_m <= 0 or sigma_d < 0:
        raise ValueError('calibration units')
    d = np.asarray(disparity, float)
    v = np.asarray(valid, bool) & np.isfinite(d) & (d > 0)
    z = np.full(d.shape, np.nan)
    sigma = z.copy()
    # Triangulation Z = f * B / d and first-order sensitivity |dZ/dd| * sigma_d = (f * B / d^2) * sigma_d
    z[v] = focal_px * baseline_m / d[v]
    sigma[v] = focal_px * baseline_m * sigma_d / d[v] ** 2
    return z, v, sigma


def experiment(output):
    """Run T11 synthetic stereo baseline (24x32, f=120 px, B=0.06 m) and focal-perturbation check."""
    # Seeded 24x32 random texture; remap(left, +4, 0) sets right[y, x] = left[y, x + 4] (disparity d = +4 px)
    left = np.random.default_rng(1101).random((24, 32))
    right, m = remap(left, 4, 0)
    # Overwrite a 6x4 flat patch in the right view to verify low-texture rejection
    right[8:14, 10:14] = .5
    d, v, margin = stereo(left, right)
    z, v, sigma = depth_from_disparity(d, v, 120, .06)
    assert v.any() and np.median(d[v]) == 4 and abs(np.median(z[v]) - 1.8) < 1e-12
    # +10% focal-length perturbation (120 -> 132 px) on fixed disparity scales depth by 1.10x (1.8 -> 1.98 m)
    bad, _, _ = depth_from_disparity(d, v, 132, .06)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / 'stereo.npz', left=left, right=right, disparity=d, valid=v, depth_m=z, sigma_depth_m=sigma)
    report = {
        'valid_fraction': float(v.mean()),
        'median_disparity_px': float(np.median(d[v])),
        'median_depth_m': float(np.median(z[v])),
        'sigma_depth_m': float(np.median(sigma[v])),
        'wrong_focal_depth_m': float(np.median(bad[v])),
        'contract': 'synthetic rectified pair, horizontal disparity, f120px B.06m; no real camera calibration',
    }
    (output / 'depth.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    experiment(p.parse_args().output)
