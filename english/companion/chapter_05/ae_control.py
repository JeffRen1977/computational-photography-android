"""Chapter 05 Auto Exposure (AE) allocation, log-smoothed proportional update, and delayed closed-loop evaluation."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np


def allocate_time_priority(
    exposure_product: float,
    t_bounds: tuple[float, float] = (0.034, 33.3),
    g_bounds: tuple[float, float] = (50.0, 1600.0),
) -> tuple[float, float, str]:
    """Allocate exposure product E = t_ms * iso using time priority (maximize t up to t_max, then raise ISO)."""
    t_min, t_max = t_bounds
    g_min, g_max = g_bounds
    e_min, e_max = t_min * g_min, t_max * g_max
    # Clamp infeasible products to hardware/motion corners before splitting.
    if exposure_product <= e_min:
        return t_min, g_min, "infeasible_lo"
    if exposure_product >= e_max:
        return t_max, g_max, "infeasible_hi"
    # Time priority: hold ISO at g_min until exposure time t reaches t_max (motion ceiling),
    # then raise ISO to meet the remaining exposure product E = t_ms * iso.
    t = min(t_max, max(t_min, exposure_product / g_min))
    g = exposure_product / t
    if g < g_min:
        g = g_min
        t = exposure_product / g
    elif g > g_max:
        g = g_max
        t = exposure_product / g
    return float(t), float(g), "ok"


def propose_exposure(
    base_product: float,
    measured: float,
    target: float = 0.18,
    beta: float = 0.5,
    e_bounds: tuple[float, float] = (1.7, 33.3 * 1600.0),
    clipped: bool = False,
) -> tuple[float, str]:
    """Log-domain smoothed proportional AE update from an actual-exposure baseline."""
    e_min, e_max = e_bounds
    # Hold current baseline if metering input is clipped, non-finite, or effectively zero.
    if clipped or measured is None or not math.isfinite(measured) or measured <= 1e-6:
        return float(base_product), "hold_invalid"
    # Log-domain proportional step: E_{n+1} = E_base * (target / measured)^beta.
    proposed = base_product * ((target / measured) ** beta)
    if proposed < e_min:
        return float(e_min), "clamped_lo"
    if proposed > e_max:
        return float(e_max), "clamped_hi"
    return float(proposed), "update"


def simulate_ae_loop(
    radiance_per_ms_iso100: list[float],
    target: float = 0.18,
    beta: float = 0.5,
    delay: int = 2,
    t_bounds: tuple[float, float] = (0.034, 33.3),
    g_bounds: tuple[float, float] = (50.0, 1600.0),
    highlight_ratio: float = 4.65,
    init_product: float = 4000.0,
    tol: float = 0.05,
    confirm_k: int = 3,
    request_base_bug: bool = False,
    highlight_cap: bool = False,
) -> dict:
    """Simulate constrained closed-loop AE using real measured scene radiances and Table 5-2 metrics."""
    e_bounds = (t_bounds[0] * g_bounds[0], t_bounds[1] * g_bounds[1])
    # A command issued after frame n takes effect on frame n + delay + 1 (FIFO queue length delay + 1).
    cmd_queue = [init_product] * (delay + 1)
    latest_cmd = init_product
    trace = []

    for n, rad in enumerate(radiance_per_ms_iso100):
        applied_E = cmd_queue.pop(0)
        t_ms, iso, alloc_flag = allocate_time_priority(applied_E, t_bounds, g_bounds)
        applied_E = t_ms * iso
        # Radiances are normalized per ms at ISO 100, so divide applied_E (ms*ISO) by 100.
        subj_raw = rad * (applied_E / 100.0)
        subj_clipped = subj_raw >= 1.0
        subj_meas = min(1.0, subj_raw)
        hi_raw = subj_raw * highlight_ratio
        hi_clipped = hi_raw >= 1.0
        rel_err = (subj_meas - target) / target

        # Buggy mode uses the latest in-flight request instead of the frame's actually applied E.
        base_E = latest_cmd if request_base_bug else applied_E
        next_E, state = propose_exposure(
            base_E, subj_meas, target=target, beta=beta, e_bounds=e_bounds, clipped=subj_clipped
        )
        # Optional highlight protection: cap E so hi_raw <= 0.98 (sacrificing dark subject target).
        if highlight_cap and rad > 0:
            max_safe_E = 0.98 * 100.0 / (rad * highlight_ratio)
            if next_E > max_safe_E:
                next_E = max(e_bounds[0], max_safe_E)
                state = "highlight_capped"

        latest_cmd = next_E
        cmd_queue.append(next_E)
        trace.append(
            {
                "frame": n,
                "radiance": rad,
                "applied_t_ms": round(t_ms, 3),
                "applied_iso": round(iso, 1),
                "applied_E": round(applied_E, 2),
                "subject_meas": round(subj_meas, 5),
                "highlight_clipped": int(hi_clipped),
                "rel_error": round(rel_err, 5),
                "next_E": round(next_E, 2),
                "state": state,
                "alloc_flag": alloc_flag,
            }
        )

    # Table 5-2 metrics computed from step frame 8 onward
    step_frame = 8
    first_entry = None
    confirm_frame = None
    streak = 0
    for r in trace[step_frame:]:
        if abs(r["rel_error"]) <= tol:
            if first_entry is None:
                first_entry = r["frame"]
            streak += 1
            if streak >= confirm_k and confirm_frame is None:
                confirm_frame = r["frame"]
        else:
            streak = 0

    tail5 = trace[-5:]
    tail_abs_err = float(np.mean([abs(r["rel_error"]) for r in tail5]))
    max_pos_overshoot = float(max(0.0, max(r["rel_error"] for r in trace[step_frame:])))
    hi_clip_frac = float(np.mean([r["highlight_clipped"] for r in trace[step_frame:]]))
    return {
        "metrics": {
            "first_entry_frame": first_entry,
            "confirm_frame": confirm_frame,
            "tail5_mean_abs_rel_err": round(tail_abs_err, 5),
            "max_pos_rel_overshoot": round(max_pos_overshoot, 5),
            "highlight_clip_fraction": round(hi_clip_frac, 4),
            "final_t_ms": trace[-1]["applied_t_ms"],
            "final_iso": trace[-1]["applied_iso"],
            "final_state": trace[-1]["state"],
        },
        "trace": trace,
    }


def experiment(output: Path, sweep_csv: Path | None = None):
    eng_dir = Path(__file__).resolve().parents[2]
    csv_path = sweep_csv or (eng_dir / "data/captures/ch05_a17/ae-sweep.csv")
    rows = list(csv.DictReader(csv_path.open()))
    # Derive the real subject radiance from 40 ms ISO 100 clean measurement
    r40 = next(r for r in rows if r["label"] == "5B_iso100_040ms")
    rad_white = float(r40["white_raw"]) / 40.0
    rad_dark = float(r40["dark_raw"]) / 40.0
    ratio = rad_white / max(rad_dark, 1e-9)

    # 40-frame 4x darkening step (frames 0..7 bright -> frames 8..39 4x darker)
    seq_dark = [rad_white] * 8 + [rad_white / 4.0] * 32
    cases = {
        "smoothed_b0p5_delay2": simulate_ae_loop(seq_dark, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0),
        "direct_b1p0_delay2": simulate_ae_loop(seq_dark, target=0.18, beta=1.0, delay=2, highlight_ratio=1.0),
        "bug_request_base_delay2": simulate_ae_loop(seq_dark, target=0.18, beta=0.5, delay=2, highlight_ratio=1.0, request_base_bug=True),
        "backlit_dark_subject_target0p18": simulate_ae_loop([rad_dark] * 40, target=0.18, beta=0.5, delay=2, highlight_ratio=ratio),
        "backlit_dark_subject_target0p30": simulate_ae_loop([rad_dark] * 40, target=0.30, beta=0.5, delay=2, highlight_ratio=ratio),
    }
    output.mkdir(parents=True, exist_ok=True)
    summary = {k: v["metrics"] for k, v in cases.items()}
    (output / "ae_control.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sweep-csv", type=Path, default=None)
    args = p.parse_args()
    experiment(args.output, args.sweep_csv)
