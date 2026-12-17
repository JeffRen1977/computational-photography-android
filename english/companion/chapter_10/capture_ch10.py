#!/usr/bin/env python3
"""Live Android Camera2 multi-camera physical-stream capture harness for Chapter 10.

Uses 100% standard public Android Camera2 APIs via BookCamCapture (Ch10MultiCamRunner):
  - Enumerates Logical Camera "0" and all physical cameras ("2" Wide, "3" Ultrawide, "4" Telephoto),
    dumping exact factory K, distortion, poseTranslation (meters), poseRotation, and sensorSyncType.
  - 10A: Simultaneous Wide (ID 2) + Ultrawide (ID 3) capture in one SessionConfiguration
         -> measures real APPROXIMATE SENSOR_TIMESTAMP skew, rectifies with real K/dist/R/t,
            and computes metric stereo depth Z = fB/d on a real two-layer scene.
  - 10B: Simultaneous Wide (ID 2) + Telephoto (ID 4) capture in one SessionConfiguration
         -> measures real cross-camera FoV overlap (~23% linear), two-layer parallax (30.7 mm baseline),
            and cross-lens color/WB difference (Worked Examples 10-1 & 10-11).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def build_ch10_spec(logical_id: str = "0") -> dict:
    return {
        "mode": "ch10_multicam",
        "logical_camera_id": logical_id,
        "width": 2048,
        "height": 1536,
        "warmup_frames": 8,
        "dump_capabilities": True,
        "pairs": [
            {"label": "10A_wide_uw",   "phys_a": "2", "phys_b": "3", "count": 5},
            {"label": "10B_wide_tele", "phys_a": "2", "phys_b": "4", "count": 3},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 10 multi-camera stereo & zoom dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch10_a17"))
    parser.add_argument("--logical-id", default="0")
    parser.add_argument("--install-apk", action="store_true")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    if args.install_apk:
        apk = Path(__file__).resolve().parents[1] / "common" / "build" / "book-camcapture.apk"
        adb(args.serial, "install", "-r", "-g", str(apk))

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = get_device_info(args.serial)
    (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    spec = build_ch10_spec(args.logical_id)
    run_capture_session(args.serial, "ch10_a17", spec, args.out, timeout_s=180)
    rep = json.loads((args.out / "ch10_multicam.json").read_text())
    for pr in rep.get("pairs", []):
        print(f"Pair {pr['label']} ({pr['phys_a']}+{pr['phys_b']}): simultaneous={pr.get('simultaneous')} frames={len(pr.get('frames', []))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
