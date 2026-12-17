#!/usr/bin/env python3
"""Live Android Camera2 low-light multi-frame burst capture harness for Chapter 09.

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  Step 1 (auto-probe): Runs a 2-frame Auto-AE probe to measure exact dim-scene EV product E = t_ms * ISO.
  Step 2 (9A stationary low-light burst, all locked AE=OFF, AF=LOCK, WB=LOCK, NR=0, Edge=0):
    - 9A_burst_iso3200: 16 equal-exposure frames at ISO 3200, t = E / 3200
        -> Nested N = 1, 2, 4, 9, 16 averaging (Eq. 9-2), FPN/bias floor (Eq. 9-3), correlation rho_n (Eq. 9-4),
           3x3 spatial smoothing vs. N=9 burst on fine texture (Sec 9.2.2), and SENSOR_TIMESTAMP span (Sec 9.6.3)
    - 9A_long4x_iso800: 2 frames at ISO 800, 4*t (same total photons & brightness as 4 x ISO 3200 frames, 1 readout)
        -> Direct paired test of 4 short frames vs. 1 long frame (Sec 9.1.5)
    - 9A_ref_iso50 (or ISO 100): 4 low-ISO long frames at same brightness -> clean empirical ground-truth reference
    - 9A_hw_isp_hq: 1 frame at ISO 3200, t with hardware NR=2, Edge=2 for single-frame ISP comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def probe_scene_ev(serial: str, camera_id: str = "0") -> tuple[float, float, int]:
    """Capture 2 quick Auto-AE JPEG-only frames to measure scene exposure product E = exp_ms * ISO."""
    probe_spec = {
        "mode": "capture",
        "camera_id": camera_id,
        "raw": False,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 6,
        "dump_capabilities": False,
        "shots": [
            {"label": "probe_ae", "ae_mode": "ON", "af_mode": "CONTINUOUS", "awb_mode": "AUTO", "count": 2},
        ],
    }
    with tempfile.TemporaryDirectory(prefix="ch09_probe_") as td:
        out_dir = Path(td)
        run_capture_session(serial, "ch09_probe", probe_spec, out_dir, timeout_s=60)
        ledger = json.loads((out_dir / "capture_ledger.json").read_text())
        act = ledger["frames"][-1]["actual"]
        exp_ms = act["SENSOR_EXPOSURE_TIME_ns"] / 1e6
        iso = int(act["SENSOR_SENSITIVITY"])
        ev_prod = exp_ms * iso
        print(f"[Probe] Auto-AE settled at exp={exp_ms:.2f} ms, ISO={iso} -> E = {ev_prod:.1f} ms*ISO")
        return ev_prod, exp_ms, iso


def build_ch09_spec(ev_prod: float, camera_id: str = "0") -> dict:
    # Target high-ISO burst at ISO 3200 so grain is clearly visible while staying inside 12-bit dynamic range
    burst_iso = 3200
    t_burst_ms = max(2.0, min(ev_prod / burst_iso, 60.0))
    # Matched 4x-integration single-frame exposure at ISO 800 (same brightness & same total photons as 4 burst frames!)
    long4_iso = 800
    t_long4_ms = t_burst_ms * 4.0
    # Empirical low-noise reference at ISO 50 (or ISO 100 if 64*t exceeds 2000 ms)
    if t_burst_ms * 64.0 <= 2000.0:
        ref_iso = 50
        t_ref_ms = t_burst_ms * 64.0
    elif t_burst_ms * 32.0 <= 2000.0:
        ref_iso = 100
        t_ref_ms = t_burst_ms * 32.0
    else:
        ref_iso = 200
        t_ref_ms = min(t_burst_ms * 16.0, 2000.0)

    print(
        f"[Calibrated Ch09] Burst 16x: ISO {burst_iso} / {t_burst_ms:.2f} ms | "
        f"Long4x 2x: ISO {long4_iso} / {t_long4_ms:.2f} ms | "
        f"Ref 4x: ISO {ref_iso} / {t_ref_ms:.2f} ms"
    )

    shots = [
        {"label": "9A_ref_lowiso",    "ae_mode": "OFF", "exposure_ns": int(round(t_ref_ms * 1e6)),   "iso": ref_iso,   "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 4},
        {"label": "9A_long4x_iso800", "ae_mode": "OFF", "exposure_ns": int(round(t_long4_ms * 1e6)), "iso": long4_iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "9A_burst_iso3200", "ae_mode": "OFF", "exposure_ns": int(round(t_burst_ms * 1e6)), "iso": burst_iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 16},
        {"label": "9A_hw_isp_hq",     "ae_mode": "OFF", "exposure_ns": int(round(t_burst_ms * 1e6)), "iso": burst_iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 2, "edge_mode": 2, "count": 1},
    ]
    return {
        "mode": "capture",
        "camera_id": camera_id,
        "raw": True,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 4,
        "dump_capabilities": True,
        "shots": shots,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 09 low-light multi-frame burst dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch09_a17"))
    parser.add_argument("--camera-id", default="0")
    parser.add_argument("--ev-prod", type=float, default=0.0, help="Optional manual E=exp_ms*ISO override; 0 = auto-probe")
    parser.add_argument("--install-apk", action="store_true")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    if args.install_apk:
        apk = Path(__file__).resolve().parents[1] / "common" / "build" / "book-camcapture.apk"
        adb(args.serial, "install", "-r", "-g", str(apk))

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = get_device_info(args.serial)
    (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    ev_prod = args.ev_prod
    if ev_prod <= 0.0:
        ev_prod, _, _ = probe_scene_ev(args.serial, args.camera_id)

    spec = build_ch09_spec(ev_prod, args.camera_id)
    run_capture_session(args.serial, "ch09_a17", spec, args.out, timeout_s=240)
    ledger = json.loads((args.out / "capture_ledger.json").read_text())
    print(f"Captured {len(ledger.get('frames', []))} Chapter 09 frames into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
