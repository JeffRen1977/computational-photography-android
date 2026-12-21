#!/usr/bin/env python3
"""Lab L16 end-to-end verification runner (offline replay + Android 17 telemetry verification).

Maps directly to Chapter 16 (Sections 16.2–16.6) and Lab L16:
  - Part 1 (Track T0, deterministic bounded replay via chapter_15/replay.py):
      * Timestamp-based pairing across unordered arrivals (Section 16.4.1, Worked example 16-7).
      * Explicit owned-buffer lifetime and single-close enforcement (`close_count == 1`)
        across normal completion, processing exceptions, queue overflow, TTL timeout,
        and lifecycle reset (Section 16.4.3, Worked example 16-10).
  - Part 2 (Track T1, Android 17 phone API 37 Camera2 telemetry via analyze_ch16.py):
      * 16A Multi-stream session matrix (`stream-matrix.csv`, Section 16.2.2): 10 combinations
        (1–5 streams) configured (`onConfigured`) and closed within ~100 ms.
      * 16B Async arrival skew (`async-timeline.csv`, Section 16.3.3 & 16.4.1): RAW_SENSOR
        arrives before TotalCaptureResult while YUV_420_888 and JPEG arrive after it on the
        shared REALTIME clock (`SystemClock.elapsedRealtimeNanos`); full-res RAW CPU copy
        P90 exceeds the 33.33 ms (30 fps) frame period (Section 16.4.4).
      * 16C Plane stride & zero-copy (`yuv-copy-bench.csv`, Section 16.4.2–16.4.3, Worked
        example 16-8): 4080x3064 YUV_420_888 has 16 bytes/row padding (`rowStride = 4096`),
        `HardwareBuffer` handle acquisition (< 0.1 ms) vs. stride-packed copy (> 15 ms),
        and `maxImages = 3` `IllegalStateException` caught with all 3 images released.
      * 16D Computational photography `captureBurst()` (`burst-bench.csv`, Section 16.5.1–16.5.2,
        Worked example 16-13): atomic 3-frame HDR bracket (quantized exposures, ~70 ms start
        span, ~109.5 ms motion window), 8-frame RAW MFNR burst at 33.33 ms (30 fps) cadence,
        and hardware ISP `NR x Edge` mode latency separation (`OFF` vs. `FAST` / `HIGH_QUALITY`).

Outputs written under `--output`:
  - `replay/replay.json`        : T0 replay trace, per-buffer close_counts, peak_pending_images
  - `derived/*.csv`, `ch16_summary.json`, `CH16_REPORT.md` : re-derived T1 tables and summary
  - `figures/ch16_*.png`        : Figures 16-6 and 16-7 regenerated from `--data`

Usage:
  PYTHONPATH=english python3 -m companion.chapter_16.run_lab_l16 \\
      --data english/data/captures/ch16_a17 --output /tmp/ch16-l16 [--demos]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..chapter_15.replay import Buffer, Ledger, experiment as run_replay
from .analyze_ch16 import analyze


def run_demos(data_dir: Path) -> None:
    """Demonstrate core Chapter 16 Worked Examples (16-2/7, 16-8, 16-9, 16-10, 16-13)."""
    print("\n=== Chapter 16 Worked Example Demos ===")

    # Demo A (WE 16-2 & 16-7): Unordered timestamp pairing & sensor frame interval
    paired: list[tuple[int, int]] = []
    led = Ledger(capacity=2, ttl=5, processor=lambda frame, payload: paired.append((frame, len(payload))))
    led.result(101, 1_000_000_000, now=1)
    led.result(102, 1_033_333_333, now=1)
    b102 = Buffer(1_033_333_333, bytes(4), 2, 2, 2, 1)
    b101 = Buffer(1_000_000_000, bytes(4), 2, 2, 2, 1)
    led.image(b102, now=2)
    led.image(b101, now=3)
    dt_ns = 1_033_333_333 - 1_000_000_000
    assert [f for f, _ in paired] == [102, 101] and b101.close_count == 1 and b102.close_count == 1
    print(f"  [PASS] Demo A (WE 16-2/7): pair order={[f for f, _ in paired]}, dt={dt_ns:,} ns ({1e9/dt_ns:.2f} fps)")

    # Demo B (WE 16-8): Strided 2x2 plane addressing + origin=1, limit=7 rejection
    raw_plane = bytes([32, 0, 64, 0, 96, 0, 128, 0])
    b_plane = Buffer(1, raw_plane, width=2, height=2, row_stride=4, pixel_stride=2)
    samples = list(b_plane.copy_plane())
    b_plane.close()
    assert samples == [32, 64, 96, 128]
    origin, limit = 1, 7
    last_offset = origin + 1 * 4 + 1 * 2  # (y=1, x=1) -> 7
    assert last_offset >= limit, "origin=1, offset 7 must fail limit=7"
    print(f"  [PASS] Demo B (WE 16-8): samples={samples}, origin=1 last_offset={last_offset} rejected for limit={limit}")

    # Demo C (WE 16-9 & 16-10): maxImages spare slots & 30 fps vs 45 ms backlog
    max_images, held = 3, 2
    can_discard = (max_images - held) >= 2
    cap_fps = 1000.0 / 45.0
    deficit_fps = 30.0 - cap_fps
    backlog_3s = deficit_fps * 3.0
    assert not can_discard and abs(backlog_3s - 23.3333333) < 1e-4
    print(
        f"  [PASS] Demo C (WE 16-9/10): maxImages-held={max_images-held} (latest safe={can_discard}), "
        f"cap={cap_fps:.3f} fps, deficit={deficit_fps:.3f} fps, 3s backlog={backlog_3s:.3f} frames"
    )

    # Demo D (WE 16-13): Check HDR 3-frame burst table in burst-bench.csv
    burst_csv = data_dir / "burst-bench.csv"
    if burst_csv.exists():
        with burst_csv.open() as f:
            hdr = [r for r in csv.DictReader(f) if r["burst_type"] == "HDR_3frame_YUV"]
        actual = [float(r["actual_exp_ms"]) for r in hdr]
        span = sum(float(r["delta_soe_ms"]) for r in hdr[1:])
        motion = span + actual[-1]
        lats = [float(r["soe_to_img_ms"]) for r in hdr]
        assert actual == [2.494, 9.998, 39.992] and abs(span - 69.501) < 0.01
        print(
            f"  [PASS] Demo D (WE 16-13): HDR actual={actual} ms, "
            f"span={span:.2f} ms, motion={motion:.2f} ms, soe_to_yuv={lats} ms"
        )


def main() -> int:
    """Run T0 replay and T1 Android 17 telemetry verification checks."""
    p = argparse.ArgumentParser(description="Run Lab L16 offline frame-contract replay and Android 17 telemetry checks.")
    p.add_argument("--data", type=Path, default=Path("english/data/captures/ch16_a17"))
    p.add_argument("--output", type=Path, default=Path("/tmp/ch16-l16"))
    p.add_argument("--demos", action="store_true", help="Print reproducible Worked Example demos (WE 16-2/7/8/9/10/13).")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Deterministic bounded replay contract (Track T0, replay.py)
    # -------------------------------------------------------------------------
    # Simulates 8 owned buffers (timestamps 0..7, 3x2 planes, row_stride=8, pixel_stride=2)
    # through capacity=2, ttl=5 ledger with out-of-order arrivals, RuntimeError on frame 2,
    # queue overflow drops, TTL timeouts, and lifecycle reset.
    run_replay(args.output / "replay")
    replay_report = json.loads((args.output / "replay" / "replay.json").read_text())
    # Invariant: every Buffer.close_count in replay.json["close_counts"] must equal 1
    # (no leaks and no double-close across normal, error, drop, timeout, and reset paths).
    assert all(c == 1 for c in replay_report["close_counts"]), "Every buffer must be released exactly once"

    # -------------------------------------------------------------------------
    # 2. Real Android 17 Camera2 telemetry verification (Track T1)
    # -------------------------------------------------------------------------
    # Re-derives CSVs, summary JSON, report, and figures into --output without modifying --data.
    bench_file = args.data / "ch16_bench.json"
    if bench_file.exists():
        summary = analyze(args.data, args.output / "figures", out_dir=args.output / "derived")

        # 16A Stream Matrix: verify all 10 stream configurations (S1..S10, 1 to 5 streams)
        # succeeded onConfigured() and closed promptly (< 150 ms median teardown).
        assert summary["exp16a"]["total_cases"] == 10
        assert summary["exp16a"]["configured_cases"] == 10, f"Expected 10/10 configured, got {summary['exp16a']}"
        assert summary["exp16a"]["median_close_ms"] < 150.0

        # 16B Async Arrival Skew (ms relative to SENSOR_TIMESTAMP start of exposure on REALTIME clock):
        # RAW arrives BEFORE TotalCaptureResult, while YUV arrives AFTER TotalCaptureResult.
        assert summary["exp16b_medians_ms"]["soe_to_raw_ms"] < summary["exp16b_medians_ms"]["soe_to_total_result_ms"]
        assert summary["exp16b_medians_ms"]["soe_to_total_result_ms"] < summary["exp16b_medians_ms"]["soe_to_yuv_ms"]
        # P90 CPU ByteBuffer copy duration (ms) for 25.1 MB RAW_SENSOR exceeds one 30 fps period (33.33 ms).
        assert summary["exp16b_medians_ms"]["raw_copy_p90_ms"] > 33.33

        # 16C YUV_420_888 Layout & Zero-Copy Handle (largest resolution = 4080x3064, index -1):
        # 64-byte HAL row alignment gives rowStride=4096 (4096 - 4080 = 16 bytes padding/row).
        # HardwareBuffer handle acquisition (< 0.1 ms) avoids stride-packed CPU copy (> 15 ms).
        max_yuv = summary["exp16c"]["resolutions"][-1]
        assert max_yuv["y_row_padding_bytes"] == 16
        assert max_yuv["hwbuffer_median_ms"] < 0.1
        assert max_yuv["stride_packed_copy_median_ms"] > 15.0
        # Backpressure test: holding 3 images in maxImages=3 ImageReader triggers IllegalStateException
        # on the 4th acquire, and finally block releases all 3 held images.
        assert "IllegalStateException" in summary["exp16c"]["max_images_exhaustion"]["caught_exception"]
        assert summary["exp16c"]["max_images_exhaustion"]["released_in_finally"] == 3

        # 16D Atomic captureBurst() & Hardware ISP Modes:
        # 3-frame HDR bracket (-2/0/+2 EV): start-to-start span ~69.5 ms, motion window (span + last exp) ~109.5 ms.
        assert len(summary["exp16d"]["hdr_exps_ms"]) == 3
        assert 65.0 <= summary["exp16d"]["hdr_3frame_span_ms"] <= 75.0
        assert 105.0 <= summary["exp16d"]["hdr_3frame_motion_span_ms"] <= 115.0
        # 8-frame MFNR RAW burst: locked to 33.33 ms (30.00 fps) inter-frame spacing.
        assert 33.0 <= summary["exp16d"]["mfnr_median_dt_ms"] <= 34.0
        # Hardware ISP NR x Edge ablation: enabling FAST adds > 20 ms YUV latency over OFF.
        isp_by_mode = {m["isp_mode"]: m for m in summary["exp16d"]["isp_mode_latency"]}
        assert isp_by_mode["FAST"]["sof_to_yuv_median_ms"] > isp_by_mode["OFF"]["sof_to_yuv_median_ms"] + 20.0
        print("\n[PASS] Lab L16 offline replay + real Android 17 Camera2 verification PASSED.")
    else:
        print(f"\n[WARN] {bench_file} not found; ran T0 replay only. Capture via capture_ch16.py or download ch16_a17 from Google Drive.")
    if args.demos:
        run_demos(args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
