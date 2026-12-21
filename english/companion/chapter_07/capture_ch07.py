#!/usr/bin/env python3
"""Live Android Camera2 controlled IQA & ISP tuning capture harness for Chapter 07.

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  7A: 10-frame locked static low-ISO RAW burst (ISO 50) -> empirical low-noise reference (3.16x lower noise)
  7B: Equal-brightness ISO sweep (ISO 200, 800, 1600, 3200 at t*ISO = const) on identical scene/geometry
      -> real linear RAW inputs for Chapter 07's 6-configuration (s, alpha) parameter sweep & 1-px shift check
  7C: Hardware ISP tuning comparison (NOISE_REDUCTION_MODE x EDGE_MODE: OFF/FAST/HIGH_QUALITY) at fixed ISO 1600
      -> real paired Camera2 hardware ISP trade-off (Worked Example 7-12)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial


def build_ch07_spec(camera_id: str = "0") -> dict:
    # Constant exposure product E = 6000 ms*ISO (well exposed on the Android 17 phone's f/1.68 lens, 0% sat):
    # ISO 50 -> 120 ms; ISO 200 -> 30 ms; ISO 800 -> 7.5 ms; ISO 1600 -> 3.75 ms; ISO 3200 -> 1.875 ms
    shots = [
        # 7A: 10-frame low-noise empirical reference burst at ISO 50 / 120 ms (all locked!)
        {"label": "7A_ref_iso50", "ae_mode": "OFF", "exposure_ns": 120_000_000, "iso": 50, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 10},
        # 7B: Equal-brightness ISO sweep (E = 6000 ms*ISO) at identical geometry/focus/WB
        {"label": "7B_iso200", "ae_mode": "OFF", "exposure_ns": 30_000_000, "iso": 200, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "7B_iso800", "ae_mode": "OFF", "exposure_ns": 7_500_000, "iso": 800, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "7B_iso1600", "ae_mode": "OFF", "exposure_ns": 3_750_000, "iso": 1600, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        {"label": "7B_iso3200", "ae_mode": "OFF", "exposure_ns": 1_875_000, "iso": 3200, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        # 7C: Hardware ISP NR x Edge comparison at fixed ISO 1600 / 3.75 ms (Worked Example 7-12)
        {"label": "7C_isp_off", "ae_mode": "OFF", "exposure_ns": 3_750_000, "iso": 1600, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 1},
        {"label": "7C_isp_fast", "ae_mode": "OFF", "exposure_ns": 3_750_000, "iso": 1600, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 1, "edge_mode": 1, "count": 1},
        {"label": "7C_isp_hq", "ae_mode": "OFF", "exposure_ns": 3_750_000, "iso": 1600, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 2, "edge_mode": 2, "count": 1},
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
    parser = argparse.ArgumentParser(description="Capture Chapter 07 controlled IQA & ISP tuning dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch07_a17"))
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

    spec = build_ch07_spec(args.camera_id)
    run_capture_session(args.serial, "ch07_a17", spec, args.out, timeout_s=240)
    ledger = json.loads((args.out / "capture_ledger.json").read_text())
    print(f"Captured {len(ledger.get('frames', []))} Chapter 07 frames into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
