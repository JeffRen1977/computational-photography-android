"""Chapter 04 Autofocus (CDAF) sharpness metric, search controllers, parabolic vertex, and frame-settling checks."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def focus_score(patch: np.ndarray) -> float:
    """Equation (4-2): mean squared adjacent horizontal and vertical gradient energy."""
    arr = np.asarray(patch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("patch must be a 2D array of size at least 2x2")
    # Horizontal diffs have shape (H, W-1); vertical diffs have shape (H-1, W).
    dx = np.diff(arr, axis=1)
    dy = np.diff(arr, axis=0)
    # Normalize by total difference count (dx.size + dy.size) so scores are comparable across ROI sizes.
    return float((np.sum(dx * dx) + np.sum(dy * dy)) / (dx.size + dy.size))


def parabolic_vertex(p0: float, s0: float, p1: float, s1: float, p2: float, s2: float) -> float:
    """Three-point quadratic interpolation vertex (handles both uniform and non-uniform diopter spacing)."""
    x = np.array([p0, p1, p2], dtype=np.float64)
    y = np.array([s0, s1, s2], dtype=np.float64)
    # Fit y = a*x^2 + b*x + c; non-uniform polyfit avoids bias when diopter steps vary (0.5 D -> 2.0 D).
    a, b, _ = np.polyfit(x, y, 2)
    # Guard against flat or upward-opening parabolas (no interior maximum).
    if a >= -1e-12:
        return float(p1)
    xv = float(-b / (2.0 * a))
    # Clamp vertex inside the bracket [min(p0, p2), max(p0, p2)] to prevent extrapolation overshoot.
    return float(np.clip(xv, min(p0, p2), max(p0, p2)))


def separability_ratio(scores: list[float]) -> float:
    """Relative prominence (max - min) / max for weak-texture confidence checks."""
    s_max = max(scores)
    s_min = min(scores)
    if s_max <= 1e-12:
        return 0.0
    return float((s_max - s_min) / s_max)


def full_scan(positions: list[float], scores: list[float], sep_threshold: float = 0.25, min_score: float = 1e-6) -> dict:
    """Full-interval CDAF baseline across all declared positions."""
    n = len(positions)
    if n != len(scores) or n < 3:
        raise ValueError("positions and scores must match and have length >= 3")
    best_i = int(np.argmax(scores))
    sep = separability_ratio(scores)
    sufficient = (scores[best_i] >= min_score) and (sep >= sep_threshold)
    if 0 < best_i < n - 1:
        vertex = parabolic_vertex(
            positions[best_i - 1], scores[best_i - 1],
            positions[best_i], scores[best_i],
            positions[best_i + 1], scores[best_i + 1],
        )
    else:
        vertex = float(positions[best_i])
    return {
        "strategy": "full_scan",
        "search_observations": n,
        "confirmation_observations": 1 if sufficient else 0,
        "distinct_positions": n,
        "best_index": best_i,
        "best_position": float(positions[best_i]),
        "parabolic_vertex": round(vertex, 4),
        "best_score": float(scores[best_i]),
        "separability": round(sep, 4),
        "state": "LOCKED" if sufficient else "INSUFFICIENT_EVIDENCE",
        "visited_indices": list(range(n)),
    }


def coarse_to_fine(
    positions: list[float],
    scores: list[float],
    step: int = 2,
    sep_threshold: float = 0.25,
    min_score: float = 1e-6,
    fallback: bool = False,
) -> dict:
    """Coarse-to-fine CDAF search with local neighbor refinement and optional full fallback."""
    n = len(positions)
    if n != len(scores) or n < 3:
        raise ValueError("positions and scores must match and have length >= 3")
    cache: dict[int, float] = {}
    visited: list[int] = []

    def measure(idx: int) -> float:
        if idx not in cache:
            cache[idx] = float(scores[idx])
            visited.append(idx)
        return cache[idx]

    # Coarse scan: sample every `step` indices and force-include the endpoint (n - 1)
    # so the near-macro boundary is always covered (e.g. 10 points for n=14, step=2).
    coarse_idx = list(range(0, n, step))
    if (n - 1) not in coarse_idx:
        coarse_idx.append(n - 1)
    for i in coarse_idx:
        measure(i)

    best_coarse = max(coarse_idx, key=lambda i: cache[i])
    # Fine refinement: evaluate immediate +/-1 neighbors bracketing the best coarse sample
    # (these also supply the 3-point stencil for parabolic_vertex).
    for delta in (-1, 1):
        nbr = best_coarse + delta
        if 0 <= nbr < n:
            measure(nbr)

    # Optional fallback: if local peak sits near a flat region or edge, scan remaining unmeasured indices
    if fallback:
        for i in range(n):
            measure(i)

    best_i = max(cache, key=lambda i: cache[i])
    observed_scores = list(cache.values())
    sep = separability_ratio(observed_scores)
    sufficient = (cache[best_i] >= min_score) and (sep >= sep_threshold)

    if (best_i - 1) in cache and (best_i + 1) in cache:
        vertex = parabolic_vertex(
            positions[best_i - 1], cache[best_i - 1],
            positions[best_i], cache[best_i],
            positions[best_i + 1], cache[best_i + 1],
        )
    else:
        vertex = float(positions[best_i])

    return {
        "strategy": "coarse_to_fine_fallback" if fallback else "coarse_to_fine",
        "search_observations": len(visited),
        "confirmation_observations": 1 if sufficient else 0,
        "distinct_positions": len(cache),
        "best_index": best_i,
        "best_position": float(positions[best_i]),
        "parabolic_vertex": round(vertex, 4),
        "best_score": float(cache[best_i]),
        "separability": round(sep, 4),
        "state": "LOCKED" if sufficient else "INSUFFICIENT_EVIDENCE",
        "visited_indices": visited,
    }


def filter_settled_frames(records: list[dict], max_diopter_err: float = 0.35) -> list[dict]:
    """Keep only frames where LENS_STATE == 0 (STATIONARY) and actual diopter matches requested."""
    valid = []
    for r in records:
        # Gate 1: Android Camera2 LENS_STATE=0 (STATIONARY); LENS_STATE=1 (MOVING) lags optically.
        if int(r["lens_state"]) != 0:
            continue
        # Gate 2: ensure returned LENS_FOCUS_DISTANCE settled within tolerance (D) of command.
        if abs(float(r["actual_diopters"]) - float(r["requested_diopters"])) > max_diopter_err:
            continue
        valid.append(r)
    return valid


def focus_error_to_set(
    candidate: float,
    valid_set: tuple[float, float] | list[float],
    state: str,
) -> float | None:
    """Equation (4-7): distance e(p, S) = min_{q in S} |p - q| to the valid target set S.

    Per Section L04.3, return None (null) rather than 0.0 whenever the AF state
    is not LOCKED (e.g., INSUFFICIENT_EVIDENCE on a weak-texture ROI or plateau).
    `valid_set` may be either a closed interval tuple `(lo, hi)` or a discrete list.
    """
    if state != "LOCKED":
        return None
    p = float(candidate)
    if isinstance(valid_set, tuple) and len(valid_set) == 2:
        lo, hi = float(valid_set[0]), float(valid_set[1])
        if lo > hi:
            lo, hi = hi, lo
        if lo <= p <= hi:
            return 0.0
        return float(min(abs(p - lo), abs(p - hi)))
    if not valid_set:
        raise ValueError("valid_set must be non-empty")
    return float(min(abs(p - float(q)) for q in valid_set))


def run_focus_score_unit_checks() -> None:
    """Verify Equation (4-2) hand-worked unit checks from Lab L04.2 Step 2."""
    # 1. Constant 3x3 patch -> 0.0
    assert focus_score(np.ones((3, 3))) == 0.0
    # 2. [0, 0, 1] tiled across 3 rows -> 12 total pairs (6 horiz + 6 vert), sum=3 -> 0.25
    assert abs(focus_score(np.tile([0.0, 0.0, 1.0], (3, 1))) - 0.25) < 1e-12
    # 3. [0, 0, 1] tiled across 2 rows -> 7 total pairs (4 horiz + 3 vert), sum=2 -> 2/7
    assert abs(focus_score(np.tile([0.0, 0.0, 1.0], (2, 1))) - (2.0 / 7.0)) < 1e-12


def experiment(output: Path, sweep_csv: Path | None = None):
    eng_dir = Path(__file__).resolve().parents[2]
    csv_path = sweep_csv or (eng_dir / "data/captures/ch04_a17/af-sweep.csv")
    rows = list(csv.DictReader(csv_path.open()))
    pos = [float(r["actual_diopters"]) for r in rows]
    report = {}
    for roi in ("crosshair_raw", "near_obj_raw", "white_raw"):
        sc = [float(r[roi]) for r in rows]
        report[roi] = {
            "full_scan": full_scan(pos, sc, sep_threshold=0.55),
            "coarse_to_fine": coarse_to_fine(pos, sc, sep_threshold=0.55),
        }
    run_focus_score_unit_checks()
    output.mkdir(parents=True, exist_ok=True)
    (output / "autofocus.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sweep-csv", type=Path, default=None)
    args = p.parse_args()
    experiment(args.output, args.sweep_csv)
