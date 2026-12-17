#!/usr/bin/env python3
"""Capture Chapter 03 real-device interpretable ISP dataset on an Android 17 phone (API 37).

Experiments captured (7 multi-stream frames: RAW_SENSOR + DNG + JPEG + YUV_420_888):
  3A. Auto-3A baseline (1 frame): locks focus, WB gains, and CCM for manual runs
      and captures paired RAW + DNG + YUV + hardware-ISP JPEG with live COLOR_CORRECTION_GAINS & CCM.
  3B. Hardware ISP single-module ablations at identical fixed exposure (15 ms), ISO (200), focus, WB, and CCM:
      - nr_mode=0 (OFF), edge_mode=0 (OFF)
      - nr_mode=2 (HIGH_QUALITY), edge_mode=0 (OFF)   [isolates hardware denoising]
      - nr_mode=0 (OFF), edge_mode=2 (HIGH_QUALITY)   [isolates hardware sharpening & overshoot]
      - nr_mode=2 (HIGH_QUALITY), edge_mode=2 (HIGH_QUALITY) [combined ISP]
  3C. Over-range vs. RAW saturation pair at fixed ISO 200:
      - 3C_iso200_20ms_clean (unsaturated RAW and within [0, 1] after WB/CCM)
      - 3C_iso200_60ms_overrange (separates RAW-clipped pixels from RAW-valid pixels pushed > 1.0 by WB/CCM)
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from capture_common import run_capture_session, write_sha256_manifest, SERIAL_PLACEHOLDER


def build_ch03_spec() -> dict:
    shots = [
        # 3A: Auto-3A baseline (records baseline exposure, ISO, focus, WB gains, and CCM)
        {
            "label": "3A_auto_baseline",
            "ae_mode": "AUTO",
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "AUTO",
            "count": 1,
        },
        # 3B: Fixed manual exposure/ISO/focus/WB/CCM, toggling hardware NR & Edge modes
        {
            "label": "3B_nr_off_edge_off",
            "ae_mode": "OFF",
            "exposure_ns": 15_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 0,
            "edge_mode": 0,
            "count": 1,
        },
        {
            "label": "3B_nr_hq_edge_off",
            "ae_mode": "OFF",
            "exposure_ns": 15_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 2,
            "edge_mode": 0,
            "count": 1,
        },
        {
            "label": "3B_nr_off_edge_hq",
            "ae_mode": "OFF",
            "exposure_ns": 15_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 0,
            "edge_mode": 2,
            "count": 1,
        },
        {
            "label": "3B_nr_hq_edge_hq",
            "ae_mode": "OFF",
            "exposure_ns": 15_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 2,
            "edge_mode": 2,
            "count": 1,
        },
        # 3C: Processing over-range vs. RAW saturation pair at fixed ISO 200
        {
            "label": "3C_iso200_20ms_clean",
            "ae_mode": "OFF",
            "exposure_ns": 20_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 0,
            "edge_mode": 0,
            "count": 1,
        },
        {
            "label": "3C_iso200_60ms_overrange",
            "ae_mode": "OFF",
            "exposure_ns": 60_000_000,
            "iso": 200,
            "af_mode": "LOCK_BASELINE",
            "awb_mode": "OFF",
            "nr_mode": 0,
            "edge_mode": 0,
            "count": 1,
        },
    ]

    return {
        "mode": "capture",
        "dump_capabilities": True,
        "camera_id": "0",
        "raw": True,
        "dng": True,
        "jpeg": True,
        "yuv": True,
        "yuv_size": "1280x720",
        "max_images": 4,
        "warmup_frames": 15,
        "shots": shots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="ADB device serial")
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR.parents[1] / "data" / "captures" / "ch03_a17",
        help="Output directory for captured Chapter 03 files",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Capture timeout in seconds")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session = f"ch03_{ts}"
    out_dir = args.out.resolve()
    spec = build_ch03_spec()
    print(f"Starting Chapter 03 capture ({session}) on {args.serial} -> {out_dir}", flush=True)
    run_capture_session(args.serial, session, spec, out_dir, timeout_s=args.timeout)
    report = json.loads((out_dir / "capture_ledger.json").read_text())

    meta = {
        "chapter": "Chapter 03: From RAW to Image: An Interpretable ISP",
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
