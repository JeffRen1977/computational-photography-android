#!/usr/bin/env python3
"""Live Android Camera2 benchmark & telemetry harness for Chapter 16 (Android 17 phone, API 37).

Uses 100% standard public Android Camera2 APIs via BookCamCapture (Ch16BenchRunner):
  16A: Multi-stream session configuration matrix (format/size combinations)
  16B: Multi-stream asynchronous event & image arrival skew (RAW + YUV + JPEG + Partial/Total results)
  16C: YUV_420_888 stride/alignment, CPU stride-copy vs HardwareBuffer zero-copy, maxImages exhaustion
  16D: Computational photography captureBurst() patterns (HDR bracket, 8-frame MFNR RAW burst, hardware ISP latency)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial, write_sha256_manifest


def read_android_thermal_profile(serial: str) -> dict:
    """Query generic Android thermal zone temperatures (mC) without device/brand identifiers."""
    cmd = (
        "for z in /sys/class/thermal/thermal_zone*; do "
        "  t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); "
        "  case \"$t\" in *cpu*|*gpu*|*tpu*|*npu*|*cam*|*skin*|*quiet*|*battery*|*BIG*|*MID*|*LITTLE*) "
        "    echo \"$t=$v\" ;; "
        "  esac; "
        "done | head -n 25"
    )
    out = adb(serial, "shell", cmd, check=False).stdout
    thermal: dict[str, int] = {}
    for line in out.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                thermal[k] = int(v)
            except ValueError:
                pass
    return thermal


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 16 Android Camera2 telemetry & benchmarks.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("english/data/captures/ch16_a17"),
        help="Output directory for pulled artifacts",
    )
    parser.add_argument("--camera-id", default="0", help="Camera2 camera ID")
    parser.add_argument("--install-apk", action="store_true", help="Install freshly built APK before capture")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    if args.install_apk:
        apk = Path(__file__).resolve().parents[1] / "common" / "build" / "book-camcapture.apk"
        if not apk.exists():
            raise FileNotFoundError(f"APK not built: {apk}")
        print(f"Installing {apk} on {args.serial}...", flush=True)
        adb(args.serial, "install", "-r", "-g", str(apk))

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = get_device_info(args.serial)
    (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    thermal_before = read_android_thermal_profile(args.serial)

    spec = {
        "mode": "ch16_bench",
        "camera_id": args.camera_id,
        "dump_capabilities": True,
    }
    run_capture_session(args.serial, "ch16_a17", spec, args.out, timeout_s=180)

    thermal_after = read_android_thermal_profile(args.serial)
    hw_profile = {
        "device": "Android 17 phone (API 37)",
        "camera_id": args.camera_id,
        "thermal_before_mC": thermal_before,
        "thermal_after_mC": thermal_after,
    }
    (args.out / "hw_profile.json").write_text(json.dumps(hw_profile, indent=2) + "\n")
    write_sha256_manifest(args.out)

    bench_path = args.out / "ch16_bench.json"
    if bench_path.exists():
        data = json.loads(bench_path.read_text())
        print("\n=== Chapter 16 Android 17 Phone Capture Summary ===")
        print(f"16A stream combinations tested: {len(data.get('exp16a_stream_matrix', []))}")
        print(f"16B async timeline frames: {len(data.get('exp16b_async_timeline', {}).get('frames', []))}")
        print(f"16C YUV resolutions tested: {len(data.get('exp16c_stride_and_copy', {}).get('yuv_resolutions', []))}")
        ex = data.get("exp16c_stride_and_copy", {}).get("max_images_exhaustion_test", {})
        print(f"16C maxImages={ex.get('max_images')} exhaustion caught: {ex.get('caught_exception')}")
        d = data.get("exp16d_comp_photo_bursts", {})
        print(f"16D HDR bracket frames: {len(d.get('hdr_bracket_burst', []))}, MFNR RAW burst: {len(d.get('mfnr_8frame_raw_burst', []))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
