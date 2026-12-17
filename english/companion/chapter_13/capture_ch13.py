#!/usr/bin/env python3
"""Live Android Camera2 capture harness for Chapter 13 (Image & Video Super-Resolution).

Uses 100% standard public Android Camera2 APIs via the installed BookCamCapture APK:
  - Take 13A (Stationary):
      1. 4x full-resolution 4080x3064 12-bit RAW + ISP JPEG on Camera 0 (Wide) ->
         ultra-clean averaged linear-light HR reference + real ISP JPEG comparison.
      2. Simultaneous Wide (ID 2) + Telephoto (ID 4) optical pair (2048x1536) via
         Ch10MultiCamRunner -> real higher-resolution optical reference (Sec. 13.1.4).
  - Take 13B (Handheld sub-pixel burst):
      60 consecutive frames (2.0 s @ 30 fps) of lossless 1280x960 I420 (YUV_420_888)
      with OIS OFF / EIS OFF + 396 Hz gyroscope via Ch12VideoRunner -> real natural
      sub-pixel phase diversity for multi-frame SR (Sec. 13.3) and video SR temporal
      consistency (Sec. 13.5).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial
from ..chapter_12.capture_ch12 import summarize_take


def run_13a(serial: str, out_dir: Path) -> None:
    # 13A-1: 4x full-res 4080x3064 RAW + JPEG stationary reference
    raw_dir = out_dir / "13A_wide_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    spec_raw = {
        "mode": "capture",
        "camera_id": "0",
        "raw": True,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 8,
        "dump_capabilities": True,
        "shots": [
            {
                "label": "13A_wide_ref",
                "count": 4,
                "ae_mode": "AUTO",
                "af_mode": "AUTO",
                "awb_mode": "AUTO",
            }
        ],
    }
    run_capture_session(serial, "ch13_a17_13a_raw", spec_raw, raw_dir, timeout_s=120)
    ledger = json.loads((raw_dir / "capture_ledger.json").read_text())
    frames = ledger.get("frames", [])
    print(f"13A_wide_raw: {len(frames)} frames captured")
    if frames:
        f0 = frames[0]
        print(
            f"  exp={f0.get('exposure_time_ns', 0)/1e6:.2f} ms, ISO={f0.get('iso')}, "
            f"focus={f0.get('focus_distance_diopters', -1):.3f} D, "
            f"raw={f0.get('raw_width')}x{f0.get('raw_height')}"
        )

    # 13A-2: Simultaneous Wide (2) + Telephoto (4) optical reference pair
    mc_dir = out_dir / "13A_wide_tele"
    mc_dir.mkdir(parents=True, exist_ok=True)
    spec_mc = {
        "mode": "ch10_multicam",
        "logical_camera_id": "0",
        "width": 2048,
        "height": 1536,
        "warmup_frames": 8,
        "dump_capabilities": False,
        "pairs": [
            {"label": "13A_wide_tele", "phys_a": "2", "phys_b": "4", "count": 3},
        ],
    }
    run_capture_session(serial, "ch13_a17_13a_tele", spec_mc, mc_dir, timeout_s=120)
    mc_rep = json.loads((mc_dir / "ch10_multicam.json").read_text())
    for pr in mc_rep.get("pairs", []):
        print(f"13A_wide_tele ({pr['phys_a']}+{pr['phys_b']}): simultaneous={pr.get('simultaneous')} frames={len(pr.get('frames', []))}")


def run_13b(serial: str, out_dir: Path, countdown: int = 3) -> None:
    burst_dir = out_dir / "13B_handheld_burst"
    burst_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "mode": "ch12_video",
        "camera_id": "0",
        "label": "13B_handheld_burst",
        "width": 1280,
        "height": 960,
        "target_fps": 30,
        "num_frames": 60,
        "countdown_sec": countdown,
        "ois_mode": 0,
        "eis_mode": 0,
        "lock_ae_awb": True,
        "dump_capabilities": False,
        "prompt": "Hold naturally by hand (2s sub-pixel SR burst)",
    }
    run_capture_session(serial, "ch13_a17_13b_burst", spec, burst_dir, timeout_s=120)
    summarize_take(burst_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 13 Super-Resolution dataset on Android 17 phone.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch13_a17"))
    parser.add_argument("--take", choices=["13A", "13B"], required=True)
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "device_info.json").exists():
        dev_info = get_device_info(args.serial)
        (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    if args.take == "13A":
        run_13a(args.serial, args.out)
    else:
        run_13b(args.serial, args.out, countdown=args.countdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
