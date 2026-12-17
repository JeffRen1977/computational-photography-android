"""T13 translation trajectories, causal/noncausal smoothing, and largest valid common crop.

Maps to Chapter 12 (Lab L12.1–L12.2, Sections 12.2–12.4, Worked Examples 12-2..12-11):
  - `smooth_path`: causal IIR smoothing (k = 0.25, 0 ms lookahead) or centered moving average
    over [i - lookahead, i + lookahead] (shortened symmetrically at sequence ends).
  - `common_crop`: largest axis-aligned valid rectangle (x0, y0, x1, y1) across the intersection
    of all warped frame validity masks, via largest-rectangle-in-histogram per row.
  - `stabilize`: aligns each frame to frame 0 using `registration.estimate(..., radius=4)` (failing
    explicitly if any match lacks texture/margin), smooths the trajectory, applies inverse lookup
    compensation `c = path - desired` via `registration.remap`, and computes the common crop.
  - `experiment`: 18-frame 24x32 RGB synthetic translation baseline at 30 fps comparing causal (0 ms)
    vs. centered (lookahead=2, 66.67 ms), writing `sequence.npz` and `video.json`.
"""
import argparse, json
from pathlib import Path
import numpy as np
from ..chapter_08.registration import estimate, remap


def smooth_path(path, k=.25, lookahead=0):
    """Smooth an (N, 2) translation trajectory [dx, dy] (px).

    When `lookahead > 0`, returns the centered moving average over the clipped window
    [max(0, i - lookahead), min(N, i + lookahead + 1)). When `lookahead == 0`, runs causal
    exponential smoothing s[i] = (1 - k) * s[i - 1] + k * p[i] initialized at s[0] = p[0].
    """
    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 2 or not 0 < k <= 1 or lookahead < 0:
        raise ValueError('trajectory contract')
    if lookahead:
        return np.array([p[max(0, i - lookahead):min(len(p), i + lookahead + 1)].mean(axis=0) for i in range(len(p))])
    out = [p[0]]
    for x in p[1:]:
        out.append((1 - k) * out[-1] + k * x)
    return np.array(out)


def common_crop(masks):
    """Find the largest-area valid rectangle (x0, y0, x1, y1) common to all (N, H, W) masks."""
    valid = np.asarray(masks, bool).all(axis=0)
    h, w = valid.shape
    heights = np.zeros(w, int)
    best = (0, (0, 0, 0, 0))
    # Monotonic stack sweep per row finds the largest rectangle of True pixels in O(H * W) time
    for y in range(h):
        heights = np.where(valid[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            current = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] > current:
                start, height = stack.pop()
                area = height * (x - start)
                if area > best[0]:
                    best = (area, (start, y - height + 1, x, y + 1))
            if current > 0 and (not stack or stack[-1][1] < current):
                stack.append((start, int(current)))
    return best[1]


def stabilize(frames, source_valid=None, lookahead=0):
    """Estimate frame-to-frame0 translations, smooth the trajectory, and remap with mask propagation.

    Returns (stabilized_frames, valid_masks, summary_dict) where `summary_dict` holds `path`,
    `desired`, `crop_xyxy`, per-frame `confidence` dicts, and `lookahead_frames`.
    """
    a = np.asarray(frames, float)
    m = np.ones(a.shape[:3], bool) if source_valid is None else np.asarray(source_valid, bool)
    path = []
    confidence = []
    for i, frame in enumerate(a):
        # Match every frame directly against frame 0 within +-4 px (no drift from chaining)
        e = {'dx': 0, 'dy': 0, 'success': True} if i == 0 else estimate(a[0], frame, 4, source_valid=m[i], reference_valid=m[0])
        if not e['success']:
            raise ValueError('unreliable trajectory; segment/recover explicitly')
        path.append([e['dx'], e['dy']])
        confidence.append(e)
    desired = smooth_path(path, lookahead=lookahead)
    out = []
    masks = []
    # `estimate` returns inverse-lookup offset p such that frame[y + dy, x + dx] aligns to frame 0;
    # remapping by (p - q) moves output content to the smoothed trajectory q
    for frame, mask, p, q in zip(a, m, path, desired):
        image, v = remap(frame, p[0] - q[0], p[1] - q[1], mask)
        out.append(image)
        masks.append(v)
    return np.array(out), np.array(masks), {
        'path': path,
        'desired': desired.tolist(),
        'crop_xyxy': common_crop(masks),
        'confidence': confidence,
        'lookahead_frames': lookahead,
    }


def experiment(output):
    """Run T13 18-frame 24x32 synthetic translation baseline and write `sequence.npz` & `video.json`."""
    rng = np.random.default_rng(1303)
    scene = rng.random((24, 32, 3))
    frames = []
    masks = []
    truth = []
    for i in range(18):
        p = [round(np.sin(i * .15)) + (-1) ** i, round(np.sin(i * .12))]
        # Shift scene by +p so frame[y, x] = scene[y - p[1], x - p[0]]
        a, m = remap(scene, -p[0], -p[1])
        frames.append(a)
        masks.append(m)
        truth.append(p)
    report = {}
    for label, lookahead in [('causal', 0), ('lookahead2', 2)]:
        out, v, s = stabilize(frames, masks, lookahead)
        path = np.array(s['path'])
        desired = np.array(s['desired'])
        x0, y0, x1, y1 = s['crop_xyxy']
        assert v[:, y0:y1, x0:x1].all()
        report[label] = {
            **s,
            'raw_acceleration_rms': float(np.sqrt(np.mean(np.diff(path, n=2, axis=0) ** 2))),
            'desired_acceleration_rms': float(np.sqrt(np.mean(np.diff(desired, n=2, axis=0) ** 2))),
            'crop_fraction': (x1 - x0) * (y1 - y0) / (24 * 32),
            'declared_lookahead_ms': lookahead * 1000 / 30,
        }
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / 'sequence.npz', frames=frames, valid=masks, truth_path=truth, timestamps_ms=np.arange(18) * 1000 / 30)
    (output / 'video.json').write_text(json.dumps(report, indent=2) + '\n')
    print({k: {n: v[n] for n in ['raw_acceleration_rms', 'desired_acceleration_rms', 'crop_fraction', 'declared_lookahead_ms']} for k, v in report.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    experiment(p.parse_args().output)
