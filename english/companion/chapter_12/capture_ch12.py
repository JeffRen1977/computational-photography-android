#!/usr/bin/env python3
"""Live Android Camera2 + Gyroscope video stabilization capture harness for Chapter 12.

Uses 100% standard public Android Camera2 + SensorManager APIs via BookCamCapture (Ch12VideoRunner):
  - Displays a live camera preview + 3-second countdown + red recording banner on the phone screen.
  - Records lossless 640x480 I420 (YUV_420_888) video at locked [30, 30] fps (~4.0 s = 120 frames).
  - Logs per-frame SENSOR_TIMESTAMP, SENSOR_FRAME_DURATION, SENSOR_EXPOSURE_TIME,
    SENSOR_ROLLING_SHUTTER_SKEW, callback arrival elapsedRealtimeNanos, reported OIS/EIS modes,
    and synchronized high-rate Sensor.TYPE_GYROSCOPE (rad/s) on the shared REALTIME clock.

Takes:
  - 12A: Handheld static aim, OIS OFF + EIS OFF (natural hand tremor)
  - 12B: Handheld slow left-to-right pan, OIS OFF + EIS OFF (pan intent + rolling shutter)
  - 12C: Handheld static aim, OIS ON + EIS ON (PREVIEW_STABILIZATION hardware comparison)
  - 12D: Handheld steady aim + independently moving foreground object, OIS OFF + EIS OFF
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

from ..common.capture_common import adb, get_device_info, run_capture_session, resolve_serial

TAKES = {
    "12A": {
        "label": "12A_static_off",
        "ois_mode": 0,
        "eis_mode": 0,
        "num_frames": 120,
        "target_fps": 30,
        "countdown_sec": 3,
        "lock_ae_awb": True,
        "prompt": "Hold naturally aiming at scene (OIS/EIS OFF)",
    },
    "12B": {
        "label": "12B_pan_off",
        "ois_mode": 0,
        "eis_mode": 0,
        "num_frames": 120,
        "target_fps": 30,
        "countdown_sec": 3,
        "lock_ae_awb": True,
        "prompt": "Pan smoothly left -> right (OIS/EIS OFF)",
    },
    "12C": {
        "label": "12C_static_ois_eis",
        "ois_mode": 1,
        "eis_mode": 2,  # CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION
        "num_frames": 120,
        "target_fps": 30,
        "countdown_sec": 3,
        "lock_ae_awb": True,
        "prompt": "Hold naturally aiming at scene (OIS ON + EIS ON)",
    },
    "12D": {
        "label": "12D_fg_motion_off",
        "ois_mode": 0,
        "eis_mode": 0,
        "num_frames": 120,
        "target_fps": 30,
        "countdown_sec": 3,
        "lock_ae_awb": True,
        "prompt": "Hold steady; move hand/object across center",
    },
}


def i420_frame_to_rgb(buf: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert a single packed I420 frame buffer (uint8) to RGB uint8 (H, W, 3)."""
    y_size = width * height
    uv_w, uv_h = width // 2, height // 2
    uv_size = uv_w * uv_h
    y = buf[:y_size].reshape(height, width).astype(np.float32)
    u = buf[y_size : y_size + uv_size].reshape(uv_h, uv_w).astype(np.float32)
    v = buf[y_size + uv_size : y_size + 2 * uv_size].reshape(uv_h, uv_w).astype(np.float32)
    u = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1) - 128.0
    v = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1) - 128.0
    r = np.clip(y + 1.402 * v, 0, 255)
    g = np.clip(y - 0.344136 * u - 0.714136 * v, 0, 255)
    b = np.clip(y + 1.772 * u, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def summarize_take(take_dir: Path) -> dict:
    rep = json.loads((take_dir / "ch12_video.json").read_text())
    frames = rep.get("frames", [])
    w, h = int(rep["width"]), int(rep["height"])
    ts = np.array([f["sensor_timestamp_ns"] for f in frames], dtype=np.int64)
    dts_ms = np.diff(ts) / 1e6 if len(ts) > 1 else np.array([])
    exps_ms = np.array([f.get("exposure_time_ns", -1) for f in frames], dtype=np.float64) / 1e6
    skews_ms = np.array([f.get("rolling_shutter_skew_ns", -1) for f in frames], dtype=np.float64) / 1e6
    cb_lat_ms = np.array(
        [
            (f["callback_arrival_elapsed_ns"] - f["sensor_timestamp_ns"]) / 1e6
            for f in frames
            if "callback_arrival_elapsed_ns" in f
        ],
        dtype=np.float64,
    )
    ois_vals = sorted({f.get("ois_mode_reported", -1) for f in frames})
    eis_vals = sorted({f.get("eis_mode_reported", -1) for f in frames})
    isos = [f.get("iso", -1) for f in frames if f.get("iso", -1) > 0]

    # Quick gyro rate check
    gyro_path = take_dir / rep["gyro_file"]
    gyro_rate_hz = 0.0
    gyro_rms_dps = [0.0, 0.0, 0.0]
    if gyro_path.exists():
        lines = gyro_path.read_text().strip().splitlines()[1:]
        if len(lines) > 2:
            g_arr = np.loadtxt(lines, delimiter=",")
            g_dt = (g_arr[-1, 0] - g_arr[0, 0]) / 1e9
            gyro_rate_hz = (len(g_arr) - 1) / g_dt if g_dt > 0 else 0.0
            gyro_rms_dps = [float(np.sqrt(np.mean(g_arr[:, c] ** 2)) * 180.0 / np.pi) for c in (2, 3, 4)]

    # Save first / middle / last contact sheet PNG for immediate visual inspection
    yuv_path = take_dir / rep["yuv_file"]
    if yuv_path.exists() and len(frames) >= 3:
        import matplotlib
        if (
            "ipykernel" not in sys.modules
            and "google.colab" not in sys.modules
            and "inline" not in matplotlib.get_backend().lower()
        ):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        frame_bytes = w * h * 3 // 2
        raw = np.fromfile(yuv_path, dtype=np.uint8)
        n_avail = len(raw) // frame_bytes
        idxs = [0, n_avail // 2, n_avail - 1]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=130)
        for ax, idx in zip(axes, idxs):
            rgb = i420_frame_to_rgb(raw[idx * frame_bytes : (idx + 1) * frame_bytes], w, h)
            ax.imshow(rgb)
            t_rel = (ts[idx] - ts[0]) / 1e9 if idx < len(ts) else 0.0
            ax.set_title(f"Frame {idx} (t={t_rel:.2f}s)", fontsize=10)
            ax.axis("off")
        fig.suptitle(
            f"{rep['label']}  |  OIS={ois_vals} EIS={eis_vals}  |  "
            f"exp={np.median(exps_ms):.2f}ms ISO={int(np.median(isos)) if isos else -1}  |  "
            f"RS skew={np.median(skews_ms):.2f}ms",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(take_dir / "preview_strip.png")
        plt.close(fig)

    summary = {
        "label": rep["label"],
        "saved_frames": len(frames),
        "dropped_frames": rep.get("dropped_frames", 0),
        "measured_fps": float(1000.0 / np.mean(dts_ms)) if len(dts_ms) else 0.0,
        "dt_mean_ms": float(np.mean(dts_ms)) if len(dts_ms) else 0.0,
        "dt_std_ms": float(np.std(dts_ms)) if len(dts_ms) else 0.0,
        "dt_min_max_ms": [float(np.min(dts_ms)), float(np.max(dts_ms))] if len(dts_ms) else [0.0, 0.0],
        "exposure_median_ms": float(np.median(exps_ms)) if len(exps_ms) else 0.0,
        "iso_median": int(np.median(isos)) if isos else -1,
        "rolling_shutter_skew_median_ms": float(np.median(skews_ms)) if len(skews_ms) else 0.0,
        "callback_minus_sensor_ts_median_ms": float(np.median(cb_lat_ms)) if len(cb_lat_ms) else 0.0,
        "ois_reported": ois_vals,
        "eis_reported": eis_vals,
        "gyro_samples": rep.get("gyro_samples", 0),
        "gyro_rate_hz": round(gyro_rate_hz, 1),
        "gyro_rms_deg_s": [round(v, 2) for v in gyro_rms_dps],
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Chapter 12 handheld video stabilization takes.")
    parser.add_argument("--serial", default=None, help="ADB device serial (default: $ANDROID_SERIAL or the only attached device)")
    parser.add_argument("--out", type=Path, default=Path("english/data/captures/ch12_a17"))
    parser.add_argument("--take", choices=list(TAKES.keys()), required=True)
    parser.add_argument("--camera-id", default="0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--install-apk", action="store_true")
    args = parser.parse_args()
    args.serial = resolve_serial(args.serial)

    if args.install_apk:
        apk = Path(__file__).resolve().parents[1] / "common" / "build" / "book-camcapture.apk"
        adb(args.serial, "install", "-r", "-g", str(apk))

    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "device_info.json").exists():
        dev_info = get_device_info(args.serial)
        (args.out / "device_info.json").write_text(json.dumps(dev_info, indent=2) + "\n")

    cfg = dict(TAKES[args.take])
    take_dir = args.out / cfg["label"]
    take_dir.mkdir(parents=True, exist_ok=True)

    spec = {
        "mode": "ch12_video",
        "camera_id": args.camera_id,
        "width": args.width,
        "height": args.height,
        "dump_capabilities": args.take == "12A",
        **cfg,
        "countdown_sec": args.countdown,
    }
    session_name = f"ch12_a17_{args.take.lower()}"
    run_capture_session(args.serial, session_name, spec, take_dir, timeout_s=90)
    summarize_take(take_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
