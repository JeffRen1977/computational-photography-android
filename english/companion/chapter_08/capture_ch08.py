#!/usr/bin/env python3
"""Live Android Camera2 multi-exposure HDR bracket capture harness for Chapter 08.

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  8A: 6-exposure manual HDR bracket spanning 9 stops (2, 8, 32, 128, 512, 1024 ms)
      at locked ISO 100 (pure analog gain), locked focus, and locked WB gains,
      with 2 frames per exposure so we can directly measure:
        - Linear RAW vs. sRGB JPEG exposure-ratio linearity (Eq. 8-1, Sec 8.2.1)
        - Real 12-bit highlight saturation collapse when clipped samples are not masked (Worked Ex 8-3)
        - Empirical normalized shadow variance v_y / t^2 (Sec 8.2.5) & precision weights (Worked Ex 8-4)
        - Inter-frame SENSOR_TIMESTAMP capture span vs. integration duration (Sec 8.1.3)
        - Multi-exposure linear HDR fusion, display-domain exposure fusion, and global/luminance tone mapping
  8B: Single-frame Auto-AE reference on the exact same stationary scene for side-by-side comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def build_ch08_spec(camera_id: str = "0") -> dict:
    # Fixed ISO 100 (well inside analog sensitivity <= 376 on the Android 17 phone), locked AF & AWB gains.
    # 6 exposures spanning 9 stops (1:512): 2, 8, 32, 128, 512, 1024 ms (2 frames each = 12 frames).
    shots = [
        {"label": "8A_exp_2ms",    "ae_mode": "OFF", "exposure_ns":     2_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8A_exp_8ms",    "ae_mode": "OFF", "exposure_ns":     8_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8A_exp_32ms",   "ae_mode": "OFF", "exposure_ns":    32_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8A_exp_128ms",  "ae_mode": "OFF", "exposure_ns":   128_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8A_exp_512ms",  "ae_mode": "OFF", "exposure_ns":   512_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8A_exp_1024ms", "ae_mode": "OFF", "exposure_ns": 1_024_000_000, "iso": 100, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "8B_auto_ae",    "ae_mode": "ON",  "af_mode": "LOCK_BASELINE",   "awb_mode": "LOCK_BASELINE", "nr_mode": 1, "edge_mode": 1, "count": 2},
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
    parser = argparse.ArgumentParser(description="Capture Chapter 08 HDR exposure bracket dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch08_a17"))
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

    spec = build_ch08_spec(args.camera_id)
    run_capture_session(args.serial, "ch08_a17", spec, args.out, timeout_s=240)
    ledger = json.loads((args.out / "capture_ledger.json").read_text())
    print(f"Captured {len(ledger.get('frames', []))} Chapter 08 frames into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
