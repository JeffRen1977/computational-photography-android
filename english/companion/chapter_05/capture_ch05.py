#!/usr/bin/env python3
"""Capture Chapter 05 real-device Auto Exposure & Dynamic Scene dataset on an Android 17 phone (API 37).

Uses standard public Android Camera2 APIs (`CONTROL_AE_MODE`, `CONTROL_AE_LOCK`,
`SENSOR_EXPOSURE_TIME`, `SENSOR_SENSITIVITY`, `SENSOR_FRAME_DURATION`, `RAW_SENSOR` + `JPEG`)
to capture 28 full-resolution frames:
  5A. Auto-AE baseline + AE Lock verification (3 frames): compares `SENSOR_EXPOSURE_TIME`
      against `SENSOR_FRAME_DURATION` and verifies `CONTROL_AE_LOCK` stability (Worked Example 5-13).
  5B. 9-exposure dynamic-range & metering-domain sweep at ISO 100 (1 ms -> 250 ms, 9 frames):
      contrasts linear RAW vs. hardware-ISP JPEG metering and dark-subject vs. bright-highlight
      saturation trade-offs (Sections 5.1 & 5.5.4).
  5C. Time-priority vs. motion-limit ISO allocation at fixed product 4000 ms*ISO (2 extra frames:
      10 ms @ ISO 400 and 5 ms @ ISO 800 paired with 40 ms @ ISO 100 from 5B).
  5D. Rolling-shutter flicker/banding window test at ISO 200 (2.0, 4.167, 8.333, 12.5, 16.667 ms,
      count=2 = 10 frames) probing 120 Hz indoor AC light modulation across 3064 rows (Section 5.5.2).
  5E. Manual exposure step latency test (10 ms -> 60 ms at ISO 100, 4 frames) auditing frame-level
      command-to-effective-exposure delay (Section 5.4.3).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from capture_common import run_capture_session, write_sha256_manifest, SERIAL_PLACEHOLDER


def build_ch05_spec() -> dict:
    shots = [
        # 5A: Auto-AE baseline + AE lock verification
        {
            "label": "5A_auto_ae_baseline",
            "ae_mode": "AUTO",
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "AUTO",
            "count": 1,
        },
        {
            "label": "5A_ae_locked",
            "ae_mode": "AUTO_LOCK",
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "LOCK_BASELINE",
            "count": 2,
        },
    ]

    # 5B: 9-exposure linear RAW vs JPEG & subject-vs-highlight sweep at fixed ISO 100
    for ms in [1, 2, 5, 10, 20, 40, 80, 150, 250]:
        shots.append(
            {
                "label": f"5B_iso100_{ms:03d}ms",
                "ae_mode": "OFF",
                "exposure_ns": int(ms * 1_000_000),
                "iso": 100,
                "af_mode": "LOCK_BASELINE",
                "awb_mode": "OFF",
                "count": 1,
            }
        )

    # 5C: Equal exposure product (4000 ms*ISO) under tighter motion limits (t_max = 10 ms, 5 ms)
    shots.append(
        {
            "label": "5C_alloc_10ms_iso400",
            "ae_mode": "OFF",
            "exposure_ns": 10_000_000,
            "iso": 400,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "count": 1,
        }
    )
    shots.append(
        {
            "label": "5C_alloc_5ms_iso800",
            "ae_mode": "OFF",
            "exposure_ns": 5_000_000,
            "iso": 800,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "count": 1,
        }
    )

    # 5D: Flicker & rolling-shutter banding test around 120 Hz (T = 8.333 ms) at ISO 200
    for tag, ns in [
        ("2p00ms", 2_000_000),
        ("4p17ms", 4_167_000),
        ("8p33ms", 8_333_000),
        ("12p50ms", 12_500_000),
        ("16p67ms", 16_667_000),
    ]:
        shots.append(
            {
                "label": f"5D_flicker_{tag}",
                "ae_mode": "OFF",
                "exposure_ns": ns,
                "iso": 200,
                "af_mode": "LOCK_BASELINE",
                "awb_mode": "OFF",
                "count": 2,
            }
        )

    # 5E: Manual exposure step latency (10 ms -> 60 ms at ISO 100)
    shots.append(
        {
            "label": "5E_step_10ms_start",
            "ae_mode": "OFF",
            "exposure_ns": 10_000_000,
            "iso": 100,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "count": 1,
        }
    )
    shots.append(
        {
            "label": "5E_step_60ms_jump",
            "ae_mode": "OFF",
            "exposure_ns": 60_000_000,
            "iso": 100,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "count": 3,
        }
    )

    return {
        "mode": "capture",
        "dump_capabilities": True,
        "camera_id": "0",
        "raw": True,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "max_images": 4,
        "warmup_frames": 6,
        "shots": shots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="ADB device serial")
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR.parents[1] / "data" / "captures" / "ch05_a17",
        help="Output directory for captured Chapter 05 files",
    )
    parser.add_argument("--timeout", type=int, default=240, help="Capture timeout in seconds")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session = f"ch05_{ts}"
    out_dir = args.out.resolve()
    spec = build_ch05_spec()
    print(f"Starting Chapter 05 AE capture ({session}) on {args.serial} -> {out_dir}", flush=True)
    run_capture_session(args.serial, session, spec, out_dir, timeout_s=args.timeout)
    report = json.loads((out_dir / "capture_ledger.json").read_text())

    meta = {
        "chapter": "Chapter 05: Auto Exposure and Dynamic Scenes",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_serial": SERIAL_PLACEHOLDER,
        "session": session,
        "frame_count": len(report.get("frames", [])),
        "file_count": 1 + sum(
            p.is_file() and p.name not in ("manifest_sha256.json", "session_info.json")
            for p in out_dir.rglob("*")
        ),
    }
    (out_dir / "session_info.json").write_text(json.dumps(meta, indent=2) + "\n")
    write_sha256_manifest(out_dir)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
