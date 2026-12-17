#!/usr/bin/env python3
"""Live Qualcomm Android Camera2 AWB & Color Science capture harness for Chapter 06.

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  6A: Auto-AWB baseline & CONTROL_AWB_LOCK (RAW + JPEG + gains + 3x3 CCM)
  6B: Camera2 AWB preset sweep (INCANDESCENT, FLUORESCENT, DAYLIGHT, CLOUDY_DAYLIGHT, SHADE)
      at locked manual exposure/ISO — verifying RAW invariance vs. hardware JPEG/gain shifts
  6C: Manual CONTROL_AWB_MODE_OFF + COLOR_CORRECTION_MODE_TRANSFORM_MATRIX sweep:
      - neutral [1,1,1,1], warm, cool, AND Worked Example 6-13 sub-unity test [0.625, 1.0, 1.0, 1.429]
        vs. rescaled [1.0, 1.6, 1.6, 2.286]
      - AUTO_OVERRIDE_TEST (passing manual gains while AWB=AUTO to verify override!)
  6D: Exposure-induced clipping test (normal vs. 4x overexposed) on the color+gray chart
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def build_ch06_spec(camera_id: str = "0") -> dict:
    # Base fixed manual exposure/ISO for apples-to-apples AWB comparison (adjusted slightly if needed)
    exp_ms = 30.0
    iso = 200
    shots = [
        # 6A: Auto-AWB baseline & lock (manual exposure/ISO fixed so only AWB varies!)
        {"name": "6A_awb_auto", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "AUTO", "awb_mode": "AUTO", "count": 2},
        {"name": "6A_awb_lock", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "count": 2},
        # 6B: Camera2 AWB preset sweep at identical fixed exposure/ISO/focus
        {"name": "6B_preset_incandescent", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "INCANDESCENT", "count": 1},
        {"name": "6B_preset_fluorescent", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "FLUORESCENT", "count": 1},
        {"name": "6B_preset_daylight", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "DAYLIGHT", "count": 1},
        {"name": "6B_preset_cloudy", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "CLOUDY_DAYLIGHT", "count": 1},
        {"name": "6B_preset_shade", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "SHADE", "count": 1},
        # 6C: Manual AWB=OFF + COLOR_CORRECTION_GAINS tests (including Worked Example 6-13 sub-unity R=0.625!)
        {"name": "6C_manual_unit", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "OFF", "wb_gains": [1.0, 1.0, 1.0, 1.0], "count": 1},
        {"name": "6C_manual_subunity_r0625", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "OFF", "wb_gains": [0.625, 1.0, 1.0, 1.42857], "count": 1},
        {"name": "6C_manual_rescaled_1p6x", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "OFF", "wb_gains": [1.0, 1.6, 1.6, 2.28571], "count": 1},
        {"name": "6C_manual_warm_bias", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "OFF", "wb_gains": [2.4, 1.0, 1.0, 1.1], "count": 1},
        {"name": "6C_manual_cool_bias", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "OFF", "wb_gains": [1.1, 1.0, 1.0, 2.4], "count": 1},
        # 6C: Verify AWB=AUTO overrides manual COLOR_CORRECTION_GAINS
        {"name": "6C_auto_override_test", "ae_mode": "OFF", "exposure_ms": exp_ms, "iso": iso, "af_mode": "LOCK_BASELINE", "awb_mode": "AUTO_OVERRIDE_TEST", "wb_gains": [2.8, 1.0, 1.0, 1.0], "count": 1},
        # 6D: Exposure-driven saturation test (normal vs bright clipped for Sec 6.5.3)
        {"name": "6D_chart_normal", "ae_mode": "OFF", "exposure_ms": 50.0, "iso": 200, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "count": 1},
        {"name": "6D_chart_clipped", "ae_mode": "OFF", "exposure_ms": 220.0, "iso": 400, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "count": 1},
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
    parser = argparse.ArgumentParser(description="Capture Chapter 06 AWB & Color Science dataset on an Android 17 phone.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch06_a17"))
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

    spec = build_ch06_spec(args.camera_id)
    run_capture_session(args.serial, "ch06_a17", spec, args.out, timeout_s=180)
    ledger = json.loads((args.out / "capture_ledger.json").read_text())
    print(f"Captured {len(ledger.get('frames', []))} Chapter 06 frames into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
