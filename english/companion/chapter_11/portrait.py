"""T12 linear layer rendering, depth-to-radius mapping, and temporal alpha smoothing.

Maps to Chapter 11 (Lab L11.1–L11.2, Sections 11.4–11.5, Worked Examples 11-2..11-11):
  - `masked_blur`: normalized (2r+1)x(2r+1) box filter with zero-padded out-of-bounds support
    (Equation 11-3), falling back to the observed pixel when background denominator == 0.
  - `render`: two-layer foreground/background alpha composite I_out = alpha * I + (1 - alpha) * B_blur.
  - `smooth_alpha`: causal exponential temporal filter alpha_bar_k = (1 - k) * alpha_bar_{k-1} + k * alpha_k
    (Equation 11-4, default k = 0.25).
  - `radius_from_depth` & `render_depth`: inverse-depth radius rule r(z) = min(r_max, kappa * |1/z - 1/z_f|)
    with sharp fallback for invalid depths (<= 0 or NaN) and nearest-integer (`np.rint`) bucket rendering.
  - `experiment`: 24x32 linear RGB hard-edge baseline comparing naive vs. layered boundary RMSE,
    12-frame alternating mask flicker, and depth bucket mapping, writing `portrait.json`, `naive.png`, `layered.png`.
"""
import argparse, json
from pathlib import Path
import numpy as np
from ..chapter_03.isp import encode_srgb


def masked_blur(image, weight, radius=3):
    """Apply a normalized (2r+1)x(2r+1) box blur weighted by per-pixel support `weight`.

    Uses zero padding on both numerator (`image * weight`) and denominator (`weight`), so pixels
    near the image border normalize over in-bounds weights only. Pixels whose window has zero total
    weight fall back to the original input `image` and return False in the support mask.
    """
    a = np.asarray(image, float)
    m = np.asarray(weight, float)
    if a.ndim != 3 or a.shape[-1] != 3 or m.shape != a.shape[:2] or np.any((m < 0) | (m > 1)) or radius < 0:
        raise ValueError('layer contract')
    h, w = m.shape
    # Zero-pad numerator and denominator together; window offsets (y, x) in 0..2*radius
    p = np.pad(a * m[..., None], ((radius, radius), (radius, radius), (0, 0)))
    q = np.pad(m, radius)
    num = np.zeros_like(a)
    den = np.zeros_like(m)
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            num += p[y:y + h, x:x + w]
            den += q[y:y + h, x:x + w]
    out = num / np.maximum(den, 1e-12)[..., None]
    # Explicit empty-support fallback to observed linear RGB instead of dividing by epsilon
    out[den == 0] = a[den == 0]
    return out, den > 0


def render(image, alpha, radius=3):
    """Render two-layer portrait bokeh: blur weighted by (1 - alpha), then composite over foreground."""
    a = np.asarray(image, float)
    alpha = np.asarray(alpha, float)
    background, v = masked_blur(a, 1 - alpha, radius)
    return alpha[..., None] * a + (1 - alpha[..., None]) * background, v | (alpha == 1)


def smooth_alpha(previous, current, k=.25):
    """Causal temporal smoothing of alpha: (1 - k) * previous + k * current (Eq. 11-4, k in (0, 1])."""
    if not 0 < k <= 1:
        raise ValueError('temporal gain')
    return (1 - k) * np.asarray(previous) + k * np.asarray(current)


def radius_from_depth(depth, valid, focus_m=1., scale_px_m=8., maximum_px=6.):
    """Declared inverse-depth radius, not an optically calibrated lens model."""
    z = np.asarray(depth, float)
    m = np.asarray(valid, bool) & np.isfinite(z) & (z > 0)
    if not np.isfinite([focus_m, scale_px_m, maximum_px]).all() or focus_m <= 0 or scale_px_m < 0 or maximum_px < 0 or z.shape != m.shape:
        raise ValueError('depth/blur contract')
    radius = np.full(z.shape, np.nan)
    radius[m] = np.minimum(maximum_px, scale_px_m * abs(1 / z[m] - 1 / focus_m))
    return radius, m


def render_depth(image, alpha, depth, depth_valid, focus_m=1.):
    """Map metric depths (m) to discrete integer radii via `np.rint` and render per radius bucket.

    Invalid depths keep their sharp original input pixel and remain False in `support`.
    """
    radius, valid = radius_from_depth(depth, depth_valid, focus_m)
    buckets = np.rint(np.nan_to_num(radius)).astype(int)
    out = np.asarray(image, float).copy()
    support = valid.copy()
    for r in np.unique(buckets[valid]):
        candidate, available = render(image, alpha, int(r))
        selected = valid & (buckets == r)
        out[selected] = candidate[selected]
        support[selected] &= available[selected]
    return out, support, radius


def experiment(output):
    """Run T12 synthetic linear-RGB portrait test (24x32), saving `portrait.json`, `naive.png`, `layered.png`."""
    from PIL import Image
    h, w = 24, 32
    # Hard foreground strip at columns 12..19 (alpha=1) over uniform blue background [0.1, 0.2, 0.8]
    alpha = np.zeros((h, w))
    alpha[:, 12:20] = 1
    image = np.zeros((h, w, 3)) + [.1, .2, .8]
    image[alpha == 1] = [.8, .1, .1]
    # Naive baseline blurs the whole image before masking -> foreground red leaks into background boundary
    naive, _ = masked_blur(image, np.ones_like(alpha))
    naive = alpha[..., None] * image + (1 - alpha[..., None]) * naive
    # Layered renderer excludes alpha==1 pixels from background support -> zero color bleed on hard edges
    layered, v = render(image, alpha)
    # Fixed 3-px background boundary band on left (cols 9..11) and right (cols 20..22) of subject
    boundary = np.zeros_like(alpha, dtype=bool)
    boundary[:, 9:12] = True
    boundary[:, 20:23] = True
    # 12-frame alternating +-1 px mask jitter smoothed causally with default k=0.25
    seq = [np.roll(alpha, (-1) ** i, axis=1) for i in range(12)]
    filtered = [seq[0]]
    for a in seq[1:]:
        filtered.append(smooth_alpha(filtered[-1], a))
    raw_flicker = float(np.mean(abs(np.diff(seq, axis=0))))
    smooth_flicker = float(np.mean(abs(np.diff(filtered, axis=0))))
    # Depth-bucket demo: subject at 1 m (r=0), background at 3 m (r=5.33 -> bucket 5), invalid pixel at (0,0)=0 m
    depth = np.where(alpha == 1, 1., 3.)
    depth[0, 0] = 0
    depth_image, depth_valid, radius = render_depth(image, alpha, depth, np.ones((h, w), bool))
    assert not depth_valid[0, 0] and abs(radius[0, 1] - 16 / 3) < 1e-12
    report = {
        'naive_background_boundary_rmse': float(np.sqrt(np.mean((naive[boundary] - image[boundary]) ** 2))),
        'layered_background_boundary_rmse': float(np.sqrt(np.mean((layered[boundary] - image[boundary]) ** 2))),
        'static_mask_flicker_raw': raw_flicker,
        'static_mask_flicker_smoothed': smooth_flicker,
        'depth_mapping': {
            'focus_m': 1.,
            'scale_px_m': 8.,
            'background_depth_m': 3.,
            'background_radius_px': float(radius[0, 1]),
            'valid_fraction': float(depth_valid.mean()),
            'implementation': 'nearest integer radius buckets; invalid depth remains invalid with sharp fallback',
        },
        'limits': 'oracle synthetic alpha; real depth uncertainty/matting and moving-mask warping are not solved',
    }
    assert report['layered_background_boundary_rmse'] < 1e-12 and smooth_flicker < raw_flicker
    output.mkdir(parents=True, exist_ok=True)
    for name, a in [('naive', naive), ('layered', layered)]:
        Image.fromarray(np.uint8(encode_srgb(a) * 255)).save(output / f'{name}.png')
    (output / 'portrait.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    experiment(p.parse_args().output)
