#!/usr/bin/env python3
"""Live Android Camera2 paired RAW+JPEG capture harness for Chapter 14 (Learning-Based ISP).

Uses 100% standard public Android Camera2 APIs via BookCamCapture:
  - Take 14A (Primary illumination, stationary):
      Auto-probes scene EV product E = exp_ms * ISO, locks focus (LOCK_BASELINE) and AWB,
      then captures pixel-aligned 4080x3064 12-bit GBRG RAW + Phone Teacher ISP JPEG:
        * 14A_clean_ref     : 4x low-ISO (ISO 50/100) frames -> ultra-clean linear target + Teacher JPEG
        * 14A_exp1p0_iso400 : 2x exposure 1.0x @ ISO 400 (base training exposure)
        * 14A_exp0p7_iso400 : 2x exposure 0.7x @ ISO 400 (held-out intermediate evaluation exposure)
        * 14A_exp0p4_iso400 : 2x exposure 0.4x @ ISO 400 (low-exposure augmentation training variant)
        * 14A_noisy_iso3200 : 2x exposure 1.0x @ ISO 3200 (visibly noisy high-ISO RAW stress test)
  - Take 14B (Shifted illumination, stationary — Section 14.5.4):
      Re-probes AE/AWB under the new light source and captures pixel-aligned clean + 0.7x + ISO 3200
      RAW+JPEG pairs with real Camera2 COLOR_CORRECTION_GAINS metadata for cross-illumination testing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from ..common.capture_common import get_device_info, run_capture_session, resolve_serial


def probe_scene_ev(serial: str, camera_id: str = "0") -> tuple[float, float, int]:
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
    with tempfile.TemporaryDirectory(prefix="ch14_probe_") as td:
        out_dir = Path(td)
        run_capture_session(serial, "ch14_probe", probe_spec, out_dir, timeout_s=60)
        ledger = json.loads((out_dir / "capture_ledger.json").read_text())
        act = ledger["frames"][-1]["actual"]
        exp_ms = act["SENSOR_EXPOSURE_TIME_ns"] / 1e6
        iso = int(act["SENSOR_SENSITIVITY"])
        ev_prod = exp_ms * iso
        wb = act.get("COLOR_CORRECTION_GAINS", [])
        print(f"[Probe] Auto-AE settled at exp={exp_ms:.2f} ms, ISO={iso} -> E={ev_prod:.1f} ms*ISO, WB={wb}")
        return ev_prod, exp_ms, iso


def build_14a_spec(ev_prod: float, camera_id: str = "0") -> dict:
    # Keep highlights strictly unsaturated (~0.85x Auto-AE target)
    ev_safe = ev_prod * 0.85
    ref_iso = 50 if (ev_safe / 50.0) <= 250.0 else 100
    t_ref_ms = max(2.0, min(ev_safe / ref_iso, 400.0))
    t_400_1p0 = max(1.0, min(ev_safe / 400.0, 200.0))
    t_400_0p7 = max(0.5, t_400_1p0 * 0.7)
    t_400_0p4 = max(0.5, t_400_1p0 * 0.4)
    t_3200 = max(0.5, min(ev_safe / 3200.0, 60.0))
    print(
        f"[Calibrated 14A] Clean Ref: ISO {ref_iso}/{t_ref_ms:.2f}ms | "
        f"ISO 400 ladder: {t_400_1p0:.2f} / {t_400_0p7:.2f} / {t_400_0p4:.2f} ms | "
        f"Noisy: ISO 3200/{t_3200:.2f}ms"
    )
    return {
        "mode": "capture",
        "camera_id": camera_id,
        "raw": True,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 6,
        "dump_capabilities": True,
        "shots": [
            {"label": "14A_clean_ref",     "ae_mode": "OFF", "exposure_ns": int(round(t_ref_ms * 1e6)),  "iso": ref_iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 2, "edge_mode": 2, "count": 4},
            {"label": "14A_exp1p0_iso400", "ae_mode": "OFF", "exposure_ns": int(round(t_400_1p0 * 1e6)), "iso": 400,     "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
            {"label": "14A_exp0p7_iso400", "ae_mode": "OFF", "exposure_ns": int(round(t_400_0p7 * 1e6)), "iso": 400,     "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
            {"label": "14A_exp0p4_iso400", "ae_mode": "OFF", "exposure_ns": int(round(t_400_0p4 * 1e6)), "iso": 400,     "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
            {"label": "14A_noisy_iso3200", "ae_mode": "OFF", "exposure_ns": int(round(t_3200 * 1e6)),    "iso": 3200,    "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        ],
    }


def build_14b_spec(ev_prod: float, camera_id: str = "0") -> dict:
    ev_safe = ev_prod * 0.85
    ref_iso = 50 if (ev_safe / 50.0) <= 250.0 else 100
    t_ref_ms = max(2.0, min(ev_safe / ref_iso, 400.0))
    t_400_0p7 = max(0.5, min((ev_safe / 400.0) * 0.7, 200.0))
    t_3200 = max(0.5, min(ev_safe / 3200.0, 60.0))
    print(
        f"[Calibrated 14B] Clean Ref: ISO {ref_iso}/{t_ref_ms:.2f}ms | "
        f"Eval 0.7x: ISO 400/{t_400_0p7:.2f}ms | Noisy: ISO 3200/{t_3200:.2f}ms"
    )
    return {
        "mode": "capture",
        "camera_id": camera_id,
        "raw": True,
        "dng": False,
        "jpeg": True,
        "yuv": False,
        "warmup_frames": 6,
        "dump_capabilities": False,
        "shots": [
            {"label": "14B_clean_ref",     "ae_mode": "OFF", "exposure_ns": int(round(t_ref_ms * 1e6)),  "iso": ref_iso, "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 2, "edge_mode": 2, "count": 2},
            {"label": "14B_exp0p7_iso400", "ae_mode": "OFF", "exposure_ns": int(round(t_400_0p7 * 1e6)), "iso": 400,     "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
            {"label": "14B_noisy_iso3200", "ae_mode": "OFF", "exposure_ns": int(round(t_3200 * 1e6)),    "iso": 3200,    "af_mode": "LOCK_BASELINE", "awb_mode": "LOCK_BASELINE", "nr_mode": 0, "edge_mode": 0, "count": 2},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 14 Learning-Based ISP paired RAW+JPEG dataset.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch14_a17"))
    parser.add_argument("--take", choices=["14A", "14B"], required=True)
    parser.add_argument("--camera-id", default="0")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "device_info.json").exists():
        dev_info = get_device_info(args.serial)
        (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    ev_prod, _, _ = probe_scene_ev(args.serial, args.camera_id)
    if args.take == "14A":
        take_dir = args.out / "14A_primary"
        take_dir.mkdir(parents=True, exist_ok=True)
        spec = build_14a_spec(ev_prod, args.camera_id)
        run_capture_session(args.serial, "ch14_a17_14a", spec, take_dir, timeout_s=180)
    else:
        take_dir = args.out / "14B_new_illum"
        take_dir.mkdir(parents=True, exist_ok=True)
        spec = build_14b_spec(ev_prod, args.camera_id)
        run_capture_session(args.serial, "ch14_a17_14b", spec, take_dir, timeout_s=180)

    ledger = json.loads((take_dir / "capture_ledger.json").read_text())
    print(f"\nCaptured {len(ledger.get('frames', []))} frames in {take_dir}:")
    for fr in ledger.get("frames", []):
        a = fr["actual"]
        print(
            f"  {fr['stem']:26s} | exp={a['SENSOR_EXPOSURE_TIME_ns']/1e6:6.2f} ms | "
            f"ISO={a['SENSOR_SENSITIVITY']:4d} | focus={a['LENS_FOCUS_DISTANCE']:.3f} D | "
            f"WB={[round(v,3) for v in a['COLOR_CORRECTION_GAINS']]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
