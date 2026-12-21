#!/usr/bin/env python3
"""T16 bounded timestamp association and explicit owned-buffer lifetime.

Implements the Chapter 15 (Section 15.7) frame-ownership ledger exercise and
serves as the core ownership primitive imported by ``projects/project_systems.py``
(P03 end-to-end replay).

Note on scope relative to Lab L15 (Section 15.8 / Table 15-2):
  - Default mode (``--output <dir>``) exercises *buffer ownership* (T16): pairing
    asynchronous image buffers and metadata results by capture timestamp, enforcing
    bounded pending stores (default ``capacity=2`` unmatched items per store,
    distinct from Table 15-2's 4-frame pipeline capacity), expiring orphans by
    TTL (``ttl=5``), and guaranteeing every owned ``Buffer`` is released
    (``close()``) exactly once across normal processing, exceptions, overflow
    drops, timeouts, and lifecycle resets. Writes ``replay.json``.
  - Pipeline mode (``--pipeline``) runs the full Table 15-2 discrete-event
    three-stage pipeline simulator (``simulate_pipeline``) and byte ledger
    (``compute_byte_ledger``): 60 frames at 30/60 fps with fixed-period arrivals,
    comparing ``serial`` (45 ms whole-frame CPU), ``baseline`` (10/20/15 ms
    independent A/B/C), ``copy`` (adds separate 10 ms COPY stage), and
    ``shared_cpu`` (A and C share one CPU), under both ideal (10000) and finite
    (4) in-flight capacities with FIFO non-preemptive scheduling and completion-
    before-arrival tie-breaking. When ``--output`` is provided, writes
    ``pipeline_replay.json``.

Usage:
  PYTHONPATH=english python3 -m companion.chapter_15.replay --output /tmp/ch15-replay [--pipeline] [--demos]
  PYTHONPATH=english python3 -m companion.chapter_15.replay --pipeline [--demos]
  PYTHONPATH=english python3 -m companion.chapter_15.replay --demos
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import OrderedDict, deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable


class Buffer:
    """Explicitly owned single-plane byte buffer with stride-checked copying.

    Enforces single-ownership lifetime invariants (Section 15.1.3 & 15.7):
    - ``copy_plane()`` validates bounds against ``width``, ``height``,
      ``row_stride``, and ``pixel_stride`` before extracting packed bytes.
    - ``close()`` transitions the buffer to closed and increments
      ``close_count``; reading after release or releasing twice raises
      ``ValueError``.
    """

    def __init__(
        self,
        timestamp: int,
        data: bytes,
        width: int,
        height: int,
        row_stride: int,
        pixel_stride: int = 1,
    ) -> None:
        self.timestamp = timestamp
        self.data = data
        self.width = width
        self.height = height
        self.row_stride = row_stride
        self.pixel_stride = pixel_stride
        self.closed = False
        self.close_count = 0

    def copy_plane(self) -> bytes:
        """Copy the strided 2D byte plane into a contiguous packed ``bytes`` object."""
        if self.closed:
            raise ValueError("use after release")
        # Minimum row stride must cover the last pixel of a row; minimum buffer
        # length must cover the last sampled byte at (height - 1, width - 1).
        min_row_bytes = (self.width - 1) * self.pixel_stride + 1
        min_total_bytes = (self.height - 1) * self.row_stride + min_row_bytes
        if (
            min(self.width, self.height, self.pixel_stride) <= 0
            or self.row_stride < min_row_bytes
            or len(self.data) < min_total_bytes
        ):
            raise ValueError("plane bounds")
        return bytes(
            self.data[y * self.row_stride + x * self.pixel_stride]
            for y in range(self.height)
            for x in range(self.width)
        )

    def close(self) -> None:
        """Release the owned buffer; raises ``ValueError`` on double release."""
        if self.closed:
            raise ValueError("double release")
        self.closed = True
        self.close_count += 1


class Ledger:
    """Bounded FIFO timestamp-association store for paired images and results.

    Buffers and result records may arrive in either order (``image()`` first or
    ``result()`` first). Once both arrive for a timestamp, ``_drain()`` invokes
    ``processor(frame, packed_payload)`` and releases the ``Buffer`` inside a
    ``finally`` block so exceptions never leak ownership. Unmatched entries are
    bounded per store by ``capacity`` (oldest-first overflow drop) and expired by
    ``ttl`` via ``expire(now)``. Completed/dropped/expired timestamps are kept in
    a 128-entry deduplication ring (``finished``), and trace events are kept in
    a 256-entry ring (``trace``).
    """

    def __init__(
        self,
        capacity: int = 2,
        ttl: int = 5,
        processor: Callable[[Any, bytes], Any] | None = None,
    ) -> None:
        if capacity < 1 or ttl <= 0:
            raise ValueError("capacity/ttl")
        self.capacity = capacity
        self.ttl = ttl
        self.processor = processor or (lambda frame, payload: len(payload))
        self.results: OrderedDict[int, tuple[Any, float]] = OrderedDict()
        self.images: OrderedDict[int, tuple[Buffer, float]] = OrderedDict()
        self.trace: deque[dict[str, Any]] = deque(maxlen=256)
        self.finished: OrderedDict[int, bool] = OrderedDict()
        self.peak_images = 0

    def _remember(self, ts: int) -> None:
        """Record ``ts`` in the bounded 128-entry deduplication history."""
        self.finished[ts] = True
        if len(self.finished) > 128:
            self.finished.popitem(last=False)

    def result(self, frame: Any, timestamp: int, now: float) -> None:
        """Register metadata/frame result for ``timestamp`` at simulated clock ``now``."""
        if timestamp in self.finished:
            return
        if timestamp in self.results:
            if self.results[timestamp][0] != frame:
                raise ValueError("conflicting result timestamp")
            return
        self.results[timestamp] = (frame, now)
        self._drain(timestamp)
        self._bound()

    def image(self, buffer: Buffer, now: float) -> None:
        """Register an owned ``Buffer`` at simulated clock ``now`` and release duplicates."""
        ts = buffer.timestamp
        if ts in self.images or ts in self.finished:
            buffer.close()
            self.trace.append({"timestamp": ts, "state": "duplicate-image-released"})
            return
        self.images[ts] = (buffer, now)
        self._drain(ts)
        self._bound()
        # Track peak pending images after bounding so overflow drops cap live occupancy
        self.peak_images = max(self.peak_images, len(self.images))

    def _drain(self, ts: int) -> None:
        """If both image and result exist for ``ts``, process payload and always close buffer."""
        if ts not in self.results or ts not in self.images:
            return
        frame, _ = self.results.pop(ts)
        buffer, _ = self.images.pop(ts)
        try:
            value = self.processor(frame, buffer.copy_plane())
            self.trace.append(
                {"frame": frame, "timestamp": ts, "state": "processed", "value": value}
            )
        except Exception as exc:
            self.trace.append(
                {
                    "frame": frame,
                    "timestamp": ts,
                    "state": "processing-error",
                    "error": type(exc).__name__,
                }
            )
        finally:
            buffer.close()
            self._remember(ts)

    def _bound(self) -> None:
        """Enforce ``self.capacity`` per store by dropping and releasing the oldest entry."""
        for store in (self.images, self.results):
            while len(store) > self.capacity:
                ts, item = store.popitem(last=False)
                if store is self.images:
                    item[0].close()
                if ts in self.images:
                    self.images.pop(ts)[0].close()
                self.results.pop(ts, None)
                self._remember(ts)
                self.trace.append({"timestamp": ts, "state": "overflow-drop"})

    def expire(self, now: float) -> None:
        """Expire all pending images/results whose age ``now - arrival >= ttl``."""
        timestamps = {
            ts
            for store in (self.images, self.results)
            for ts, item in store.items()
            if now - item[1] >= self.ttl
        }
        for ts in sorted(timestamps):
            if ts in self.images:
                self.images.pop(ts)[0].close()
            self.results.pop(ts, None)
            self._remember(ts)
            self.trace.append({"timestamp": ts, "state": "timeout"})

    def reset(self) -> None:
        """Release all pending buffers and clear active/dedup state on session reset."""
        for buffer, _ in self.images.values():
            buffer.close()
        self.images.clear()
        self.results.clear()
        self.finished.clear()
        self.trace.append({"state": "lifecycle-reset"})


def experiment(output: Path) -> None:
    """Run the scripted 8-buffer T16 ownership replay and write ``replay.json``.

    Fixture: 8 buffers of a 3x2 byte plane (``row_stride=8``, ``pixel_stride=2``,
    16-byte backing store; ``copy_plane`` reads offsets 0, 2, 4, 8, 10, 12 = 6 bytes).
    Exercises normal pairing (0, 7), result-before-image + processor exception (2),
    FIFO capacity-2 overflow drops (1, 3), TTL=5 timeouts (4, 5), and lifecycle reset (6).
    """
    buffers = [Buffer(i, bytes(range(16)), 3, 2, 8, 2) for i in range(8)]
    ledger = Ledger(
        processor=lambda frame, payload: (
            (_ for _ in ()).throw(RuntimeError()) if frame == 2 else len(payload)
        )
    )
    ledger.image(buffers[0], 0)
    ledger.result(0, 0, 1)
    ledger.result(2, 2, 1)
    ledger.image(buffers[2], 1)
    for i in [1, 3, 4, 5]:
        ledger.image(buffers[i], 2)
    ledger.expire(8)
    ledger.result(7, 7, 9)
    ledger.image(buffers[7], 9)
    ledger.image(buffers[6], 10)
    ledger.reset()

    assert all(b.close_count == 1 for b in buffers)
    assert not ledger.images and not ledger.results

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "trace": list(ledger.trace),
        "close_counts": [b.close_count for b in buffers],
        "peak_pending_images": ledger.peak_images,
        "mode": "offline owned-byte replay; TTL/arrival clock simulated, no device measurements",
    }
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


def run_demos() -> None:
    """Verify additional T16 contracts (duplicate, bounds, lifetime) and Ch 15 Worked Examples."""
    print("\n=== Chapter 15 T16 Contract & Worked Example Demos ===")

    # Demo A (Sec. 15.7): Duplicate image release + Buffer bounds/use-after-release/double-release
    led = Ledger(capacity=2, ttl=5)
    b_orig = Buffer(42, bytes(range(16)), 3, 2, 8, 2)
    b_dup = Buffer(42, bytes(range(16)), 3, 2, 8, 2)
    packed = b_orig.copy_plane()
    assert list(packed) == [0, 2, 4, 8, 10, 12], f"Unexpected 3x2 offsets: {list(packed)}"
    led.image(b_orig, 0)
    led.image(b_dup, 0)
    assert b_dup.close_count == 1 and led.trace[-1]["state"] == "duplicate-image-released"
    led.reset()
    assert b_orig.close_count == 1

    # Buffer bounds, use-after-release, and double-release guards
    b_short = Buffer(99, bytes(12), 3, 2, 8, 2)  # needs >= 13 bytes (offset 12)
    for label, fn in [
        ("plane bounds", b_short.copy_plane),
        ("use after release", b_orig.copy_plane),
        ("double release", b_orig.close),
    ]:
        try:
            fn()
        except ValueError as exc:
            assert label in str(exc)
        else:
            raise AssertionError(f"Expected ValueError({label!r})")
    b_short.close()
    print("  [PASS] Demo A (Sec. 15.7): 3x2 offsets=[0,2,4,8,10,12], duplicate closed once, bounds/UAF/double-free guarded")

    # Demo B (WE 15-4, 15-5, 15-6, 15-13): Storage, stride, peak live payload
    px = 4000 * 3000
    raw12_b = px * 12 // 8
    raw16_b = px * 2
    stride_b = 6144 * 3000
    rgb_f32_b = px * 3 * 4
    r1_raw12_b = 4096 * 3072 * 12 // 8
    assert raw12_b == 18_000_000 and raw16_b == 24_000_000 and stride_b - raw12_b == 432_000
    assert 8 * raw12_b + rgb_f32_b == 288_000_000 and r1_raw12_b == 18_874_368
    print(
        f"  [PASS] Demo B (WE 15-4/5/6/13): RAW12={raw12_b:,} B ({raw12_b/2**20:.4f} MiB), "
        f"u16={raw16_b:,} B, stride+={stride_b-raw12_b:,} B, 8*RAW12+RGB={8*raw12_b+rgb_f32_b:,} B, "
        f"4096x3072 RAW12={r1_raw12_b/2**20:.0f} MiB"
    )

    # Demo C (WE 15-7): 30 fps single-copy effective payload traffic
    rw_bps = raw12_b * 30
    assert rw_bps * 2 == 1_080_000_000
    print(f"  [PASS] Demo C (WE 15-7): 1 copy @ 30 fps = {rw_bps/1e6:.0f} MB/s R + {rw_bps/1e6:.0f} MB/s W = {rw_bps*2/1e9:.2f} GB/s")

    # Demo D (WE 15-8, 15-9, 15-10, 15-11): Three-stage pipeline, tie-breaking, shared CPU
    s1, s2, s3 = 10, 20, 15
    serial_ms = s1 + s2 + s3
    ideal_fps = 1000 / max(s1, s2, s3)
    shared_cpu_ms = s1 + s3
    shared_fps = 1000 / shared_cpu_ms
    assert serial_ms == 45 and ideal_fps == 50.0 and shared_fps == 40.0
    print(
        f"  [PASS] Demo D (WE 15-8/9/10/11): serial={serial_ms} ms, ideal={ideal_fps:.0f} fps, "
        f"shared CPU ({shared_cpu_ms} ms)={shared_fps:.0f} fps, 30/60 fps dt={1000/30:.2f}/{1000/60:.2f} ms"
    )


PIPELINE_CONFIGS: dict[str, list[tuple[str, int, str]]] = {
    "serial": [("ALL", 45, "CPU")],
    "baseline": [("A", 10, "A"), ("B", 20, "B"), ("C", 15, "C")],
    "copy": [("A", 10, "A"), ("COPY", 10, "COPY"), ("B", 20, "B"), ("C", 15, "C")],
    "shared_cpu": [("A", 10, "CPU"), ("B", 20, "B"), ("C", 15, "CPU")],
}


def _nearest_rank_p90(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def compute_byte_ledger(width: int = 4000, height: int = 3000) -> dict[str, Any]:
    """Compute Table 15-2 / WE 15-4..15-7 & 15-13 image payload and copy traffic ledger."""
    px = width * height
    raw12_b = px * 12 // 8
    raw16_b = px * 2
    stride_6144_b = 6144 * height
    rgb_f32_b = px * 3 * 4
    single_copy_rw_bps = raw12_b * 30 * 2
    return {
        "resolution": f"{width}x{height}",
        "raw12_packed_bytes": raw12_b,
        "raw12_packed_mib": round(raw12_b / 2**20, 4),
        "raw16_bytes": raw16_b,
        "stride_6144_bytes": stride_6144_b,
        "stride_6144_overhead_bytes": stride_6144_b - raw12_b,
        "rgb_float32_bytes": rgb_f32_b,
        "peak_8_raw12_plus_rgb_f32_bytes": 8 * raw12_b + rgb_f32_b,
        "single_copy_30fps_read_write_GB_s": round(single_copy_rw_bps / 1e9, 3),
        "ref_4096x3072_raw12_bytes": 4096 * 3072 * 12 // 8,
        "note": "payload bytes only; excludes Python object overhead and power consumption",
    }


def simulate_pipeline(
    stages: list[tuple[str, int, str]],
    fps: int,
    num_frames: int = 60,
    capacity: int = 10000,
    record_events: bool = False,
) -> dict[str, Any]:
    """Run the Table 15-2 deterministic discrete-event pipeline simulation.

    Rules:
      - Fixed-period arrivals ``t_i = i * Fraction(1000, fps)`` (ms, exact arithmetic).
      - FIFO queue per resource, non-preemptive, schedule immediately when idle.
      - Completion events are processed strictly before arrival events at the same timestamp.
      - Total ``in_flight`` counts both waiting and processing frames; new arrivals are dropped
        when ``in_flight >= capacity``.
    """
    if fps <= 0 or num_frames < 1 or capacity < 1 or not stages:
        raise ValueError("invalid pipeline parameters")
    dt = Fraction(1000, fps)
    # Heap items: (timestamp_ms, kind_order, seq, payload); kind_order 0=completion, 1=arrival.
    heap: list[tuple[Fraction, int, int, Any]] = []
    seq = 0
    for fid in range(num_frames):
        heapq.heappush(heap, (fid * dt, 1, seq, fid))
        seq += 1

    resources = sorted({res for _, _, res in stages})
    busy: dict[str, bool] = {res: False for res in resources}
    queues: dict[str, deque[tuple[int, int]]] = {res: deque() for res in resources}
    arrivals: dict[int, Fraction] = {}
    completions: dict[int, Fraction] = {}
    enqueue_time: dict[tuple[int, int], Fraction] = {}
    stage_waits: dict[str, list[float]] = {name: [] for name, _, _ in stages}
    events: list[dict[str, Any]] = []

    in_flight = 0
    peak_in_flight = 0
    dropped = 0
    dropped_frames: list[int] = []

    while heap:
        t = heap[0][0]
        comps: list[tuple[int, int, str]] = []
        arrs: list[int] = []
        while heap and heap[0][0] == t:
            _, kind, _, payload = heapq.heappop(heap)
            if kind == 0:
                comps.append(payload)
            else:
                arrs.append(payload)

        # 1. Completions before arrivals at identical timestamp (deterministic by frame, stage)
        comps.sort(key=lambda item: (item[0], item[1]))
        for fid, sidx, res in comps:
            busy[res] = False
            sname = stages[sidx][0]
            if record_events:
                events.append({"t_ms": round(float(t), 3), "event": "complete", "frame": fid, "stage": sname, "resource": res})
            if sidx + 1 < len(stages):
                _, _, next_res = stages[sidx + 1]
                queues[next_res].append((fid, sidx + 1))
                enqueue_time[(fid, sidx + 1)] = t
            else:
                completions[fid] = t
                in_flight -= 1

        # 2. Fixed-period arrivals (drop new arrival when total in-flight reaches capacity)
        arrs.sort()
        for fid in arrs:
            if in_flight < capacity:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
                arrivals[fid] = t
                _, _, first_res = stages[0]
                queues[first_res].append((fid, 0))
                enqueue_time[(fid, 0)] = t
                if record_events:
                    events.append({"t_ms": round(float(t), 3), "event": "arrive", "frame": fid, "in_flight": in_flight})
            else:
                dropped += 1
                dropped_frames.append(fid)
                if record_events:
                    events.append({"t_ms": round(float(t), 3), "event": "drop", "frame": fid, "in_flight": in_flight})

        # 3. Schedule idle resources in FIFO order
        for res in resources:
            if not busy[res] and queues[res]:
                fid, sidx = queues[res].popleft()
                sname, sdur, _ = stages[sidx]
                wait_ms = float(t - enqueue_time[(fid, sidx)])
                stage_waits[sname].append(wait_ms)
                busy[res] = True
                if record_events:
                    events.append({"t_ms": round(float(t), 3), "event": "start", "frame": fid, "stage": sname, "resource": res, "wait_ms": round(wait_ms, 3)})
                heapq.heappush(heap, (t + sdur, 0, seq, (fid, sidx, res)))
                seq += 1

    completed_ids = sorted(completions)
    latencies = [float(completions[fid] - arrivals[fid]) for fid in completed_ids]
    comp_times = [completions[fid] for fid in completed_ids]
    completion_interval_fps = (
        round(float((len(comp_times) - 1) * 1000 / (comp_times[-1] - comp_times[0])), 2)
        if len(comp_times) > 1
        else 0.0
    )
    wait_summary = {
        sname: {
            "median_ms": round(sorted(vals)[len(vals) // 2], 3) if vals else 0.0,
            "p90_ms": round(_nearest_rank_p90(vals) or 0.0, 3),
            "max_ms": round(max(vals), 3) if vals else 0.0,
        }
        for sname, vals in stage_waits.items()
    }
    p90_lat = _nearest_rank_p90(latencies)
    result: dict[str, Any] = {
        "fps_in": fps,
        "num_frames": num_frames,
        "capacity": capacity,
        "completed": len(completed_ids),
        "dropped": dropped,
        "dropped_frames": dropped_frames,
        "peak_in_flight": peak_in_flight,
        "first_frame_ms": round(latencies[0], 3) if latencies else None,
        "median_latency_ms": round(sorted(latencies)[len(latencies) // 2], 3) if latencies else None,
        "p90_latency_ms": round(p90_lat, 3) if p90_lat is not None else None,
        "max_latency_ms": round(max(latencies), 3) if latencies else None,
        "completion_interval_fps": completion_interval_fps,
        "stage_wait_ms": wait_summary,
        "per_frame_latency_ms": [round(v, 3) for v in latencies],
    }
    if record_events:
        result["events"] = events
    return result


def pipeline_experiment(output: Path | None = None, num_frames: int = 60) -> dict[str, Any]:
    """Run the full Table 15-2 matrix (4 topologies x 30/60 fps x ideal/finite capacity)."""
    runs: dict[str, dict[str, Any]] = {}
    print("\n=== Table 15-2 Discrete-Event Pipeline Replay (60 frames) ===")
    for fps in (30, 60):
        for cap in (10000, 4):
            print(f"  -- {fps} fps, capacity={cap} --")
            for name, stages in PIPELINE_CONFIGS.items():
                key = f"{name}_{fps}fps_cap{cap}"
                res = simulate_pipeline(
                    stages,
                    fps=fps,
                    num_frames=num_frames,
                    capacity=cap,
                    record_events=(fps == 60 and cap == 4),
                )
                runs[key] = res
                print(
                    f"    {name:11s}: comp={res['completed']:2d}, drop={res['dropped']:2d}, "
                    f"peak={res['peak_in_flight']:2d}, first={res['first_frame_ms']:5.1f} ms, "
                    f"p90={res['p90_latency_ms']:6.2f} ms, rate={res['completion_interval_fps']:5.2f} fps"
                )
    ledger = compute_byte_ledger()
    report: dict[str, Any] = {
        "schema": "ch15-table15-3-pipeline-v1",
        "mode": "offline discrete-event simulation; fixed-period arrivals, no device measurements",
        "configs": {name: [{"stage": s, "ms": d, "resource": r} for s, d, r in st] for name, st in PIPELINE_CONFIGS.items()},
        "byte_ledger": ledger,
        "runs": runs,
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "pipeline_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chapter 15 T16 bounded ownership & Table 15-2 pipeline replay.")
    parser.add_argument("--output", type=Path, default=None, help="Directory to write replay.json (and pipeline_replay.json with --pipeline).")
    parser.add_argument("--pipeline", action="store_true", help="Run Table 15-2 60-frame discrete-event pipeline replay & byte ledger.")
    parser.add_argument("--demos", action="store_true", help="Run extra T16 contract & WE 15-4..15-13 demos.")
    args = parser.parse_args()
    if args.output is None and not args.demos and not args.pipeline:
        parser.error("Provide --output <dir>, --pipeline, and/or --demos.")
    if args.output is not None:
        experiment(args.output)
    if args.pipeline:
        pipeline_experiment(args.output)
    if args.demos:
        run_demos()
