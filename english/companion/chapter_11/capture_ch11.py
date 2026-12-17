#!/usr/bin/env python3
"""Live Android Camera2 optical DoF focus-sweep & dual-camera bokeh capture harness for Chapter 11.

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  11A (Session 1): Manual optical focus sweep on Camera 0 (f/1.68, 6.90 mm) across
      LENS_FOCUS_DISTANCE = [0.25, 0.75, 1.5, 2.25, 3.0, 3.75, 4.5, 5.5] D (count=2/pos for VCM settle)
      at locked AE & WB -> real optical foreground/background bokeh role-swap (Worked Example 11-13)
      + 11C 7-frame stationary sequence for temporal alpha smoothing (Sec. 11.5).
  11B (Session 2): Simultaneous Physical 2 (Wide) + Physical 3 (Ultrawide) capture via Ch10MultiCamRunner
      -> real metric stereo depth Z (with explicit invalid/low-texture masks) piped into portrait.py!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def build_ch11_focus_spec(camera_id: str = "0") -> dict:
    shots = [
        {"label": "11A_auto_base", "ae_mode": "ON", "af_mode": "CONTINUOUS", "awb_mode": "AUTO", "nr_mode": 2, "edge_mode": 2, "count": 1},
    ]
    for d in [0.25, 0.75, 1.5, 2.25, 3.0, 3.75, 4.5, 5.5]:
        tag = f"{d:.2f}".replace(".", "p")
        shots.append({
            "label": f"11A_foc_{tag}D",
            "ae_mode": "LOCK_BASELINE",
            "af_mode": "OFF",
            "focus_diopters": d,
            "awb_mode": "LOCK_BASELINE",
            "nr_mode": 2,
            "edge_mode": 2,
            "count": 2,
        })
    shots.append({
        "label": "11C_static_seq",
        "ae_mode": "LOCK_BASELINE",
        "af_mode": "LOCK_BASELINE",
        "awb_mode": "LOCK_BASELINE",
        "nr_mode": 2,
        "edge_mode": 2,
        "count": 7,
    })
    return {
        "mode": "capture",
        "camera_id": camera_id,
        "raw": False,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 6,
        "dump_capabilities": True,
        "shots": shots,
    }


def build_ch11_stereo_spec(logical_id: str = "0") -> dict:
    return {
        "mode": "ch10_multicam",
        "logical_camera_id": logical_id,
        "width": 2048,
        "height": 1536,
        "warmup_frames": 8,
        "dump_capabilities": False,
        "pairs": [
            {"label": "11B_wide_uw", "phys_a": "2", "phys_b": "3", "count": 3},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 11 optical DoF focus sweep & dual-camera bokeh dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch11_a17"))
    parser.add_argument("--camera-id", default="0")
    parser.add_argument("--install-apk", action="store_true")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    if args.install_apk:
        apk = Path(__file__).resolve().parents[1] / "common" / "build" / "book-camcapture.apk"
        adb(args.serial, "install", "-r", "-g", str(apk))

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = get_device_info(args.serial)
    (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    # 11A + 11C focus sweep + static sequence
    run_capture_session(args.serial, "ch11_focus", build_ch11_focus_spec(args.camera_id), args.out, timeout_s=180)
    # 11B simultaneous Wide + Ultrawide for metric stereo depth
    stereo_dir = args.out / "stereo"
    stereo_dir.mkdir(parents=True, exist_ok=True)
    run_capture_session(args.serial, "ch11_stereo", build_ch11_stereo_spec(args.camera_id), stereo_dir, timeout_s=120)

    ledger = json.loads((args.out / "capture_ledger.json").read_text())
    mc = json.loads((stereo_dir / "ch10_multicam.json").read_text())
    print(f"Captured {len(ledger.get('frames', []))} focus/sequence frames + {len(mc['pairs'][0].get('frames', []))} dual-physical stereo pairs into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
